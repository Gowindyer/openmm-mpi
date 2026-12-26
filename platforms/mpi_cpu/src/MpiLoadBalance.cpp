#include "MpiLoadBalance.h"
#include "MpiCpuPlatform.h"
#include "MpiNeighborList.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numeric>

using namespace OpenMM;
using namespace std;

namespace {
using Weight = unsigned long long;

// Split in proportion to the number of ranks on each side, including
// non-power-of-two counts. Reserve at least one bin for every child.
void split(const vector<Weight>& prefix, vector<int>& cuts, int left, int right) {
    if (right-left < 2)
        return;
    int mid = left+(right-left)/2;
    int lo = cuts[left]+(mid-left), hi = cuts[right]-(right-mid);
    Weight total = prefix[cuts[right]]-prefix[cuts[left]];
    int count = right-left, part = mid-left;
    Weight target = prefix[cuts[left]]+(total/count)*part+(total%count)*part/count;
    int cut = lower_bound(prefix.begin()+lo, prefix.begin()+hi+1, target)-prefix.begin();
    if (cut > hi || (cut > lo && target-prefix[cut-1] < prefix[cut]-target))
        --cut;
    // Put the boundary halfway through an empty gap, away from both
    // neighboring clusters. This avoids cutting halos through a membrane.
    auto span = equal_range(prefix.begin()+lo, prefix.begin()+hi+1, prefix[cut]);
    cuts[mid] = int(span.first-prefix.begin()+(span.second-span.first-1)/2);
    split(prefix, cuts, left, mid);
    split(prefix, cuts, mid, right);
}

Weight peak(const vector<Weight>& prefix, const vector<int>& cuts) {
    Weight largest = 0;
    for (size_t i = 1; i < cuts.size(); i++)
        largest = max(largest, prefix[cuts[i]]-prefix[cuts[i-1]]);
    return largest;
}
}

int MpiLoadBalance::parseInterval(const string& value) {
    int n = 0;
    auto end = value.data()+value.size();
    auto result = from_chars(value.data(), end, n);
    return (result.ec == errc() && result.ptr == end && n > 0) ? n : 0;
}

void MpiLoadBalance::initialize(MpiCpuData& data, const string& selection, int steps) {
    mode = selection;
    interval = steps;
    intervalText = to_string(steps);
    if (selection != "Off" && data.size > 1) {
        if (data.size > (numeric_limits<int>::max()-1)/binsPerRank)
            throw OpenMMException("MpiCpu balance grid exceeds the MPI count limit");
        cuts.resize(data.size+1);
        reset(data);
    }
}

void MpiLoadBalance::reset(MpiCpuData& data) {
    age = 0;
    sampling = false;
    for (int i = 0; i < (int) cuts.size(); i++)
        cuts[i] = i*binsPerRank;
    data.diagnostics.cuts = cuts;
}

int MpiLoadBalance::slab(double fraction) const {
    int bin = min(cuts.back()-1, int(fraction*cuts.back()));
    return int(upper_bound(cuts.begin(), cuts.end(), bin)-cuts.begin())-1;
}

void MpiLoadBalance::beginForce(const MpiCpuData& data) {
    // Each force request starts a fresh sample. Only the Verlet kernel
    // advances the cadence, so getState() cannot trigger a repartition.
    sampling = active() && age == interval-1 && mode == "PairWork";
    if (sampling) {
        work.resize(max(size_t(1), data.workerForces.size()));
        for (auto& row : work) {
            // A previously dense rank may now have few or no particles.
            if (row.capacity()/4 > data.owned.size())
                vector<Weight>().swap(row);
            row.assign(data.owned.size(), 0);
        }
    }
}

bool MpiLoadBalance::update(MpiCpuData& data) {
    if (!active() || ++age != interval)
        return false;
    age = 0;
    double start = data.profile.enabled ? MPI_Wtime() : 0;
    // Bin post-integration coordinates. Charge the work just consumed to
    // the particle that would own each task after normal migration.
    vector<Weight> prefix(cuts.back()+1);
    double length = data.box[0][0];
    for (size_t i = 0; i < data.owned.size(); i++) {
        double x = fmod(data.owned[i].position[0], length);
        if (x < 0)
            x += length;
        int bin = min(cuts.back()-1, int((x/length)*cuts.back()));
        Weight weight = 1;
        if (sampling)
            for (const auto& row : work)
                weight += row[i];
        prefix[bin+1] += weight;
    }
    sampling = false;
    data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, prefix.data()+1,
                      cuts.back(), MPI_UNSIGNED_LONG_LONG, MPI_SUM, data.comm);
    partial_sum(prefix.begin(), prefix.end(), prefix.begin());
    Weight before = peak(prefix, cuts), after = before;
    // Rank zero decides. A single broadcast makes the change collective
    // even on heterogeneous hosts with different floating point behavior.
    vector<int> proposal(cuts.size(), 0);
    if (!data.rank && double(before)*data.size > 1.2*prefix.back()) {
        proposal.back() = cuts.back();
        split(prefix, proposal, 0, data.size);
        if (peak(prefix, proposal) > 0.9*before)
            proposal.back() = 0;
    }
    data.profile.call(MpiProfile::MpiControl, MPI_Bcast, proposal.data(), int(proposal.size()), MPI_INT, 0, data.comm);
    const bool changed = proposal.back() != 0;
    auto& d = data.diagnostics;
    if (changed) {
        cuts.swap(proposal);
        after = peak(prefix, cuts);
        d.cuts = cuts;
        d.rebalances++;
        if (data.neighbors)
            data.neighbors->invalidate();
    }
    d.balanceChecks++;
    d.imbalanceBefore = double(before)*data.size/prefix.back();
    d.imbalanceAfter = double(after)*data.size/prefix.back();
    if (data.profile.enabled) {
        auto& p = data.profile;
        if (p.balanceChecks == 0) {
            p.firstImbalance = d.imbalanceBefore;
            p.firstPrediction = d.imbalanceAfter;
        }
        p.balanceChecks++;
        p.rebalances += changed;
        p.balanceSeconds += MPI_Wtime()-start;
    }
    return changed;
}
