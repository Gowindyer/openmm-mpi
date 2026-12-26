#include "MpiLoadBalance.h"
#include "MpiCpuPlatform.h"
#include "MpiNeighborList.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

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

// Rank-zero estimator in units of one sampled interaction. The count prefix
// describes the ordinary post-step owners, before any cuts move.
struct DomainCost {
    const vector<Weight>& work;
    const vector<Weight>& particles;
    const vector<Weight>& crossings;
    const vector<int>& old;
    int snapshot, list, interval;
    double candidatesPerWork;

    // Number of external particles in the two periodic strips of an
    // interval. Count each particle once even if the strips overlap.
    Weight ghosts(int a, int b, int width) const {
        const int n = old.back();
        if (2LL*width >= n-(b-a))
            return particles.back()-(particles[b]-particles[a]);
        Weight left = a >= width ? particles[a]-particles[a-width] :
                      particles[a]+(particles.back()-particles[n-(width-a)]);
        Weight right = n-b >= width ? particles[b+width]-particles[b] :
                       (particles.back()-particles[b])+particles[width-(n-b)];
        return left+right;
    }

    double score(int rank, int a, int b, bool change) const {
        double tasks = work[b]-work[a];
        double owned = particles[b]-particles[a];
        double slots = ghosts(a, b, snapshot);
        // Position and reverse force payload for potential list partners.
        double bytes = 2.0*sizeof(Vec3)*ghosts(a, b, list);
        // Pack, transfer and unpack each 64-bit word. A crossing requires updating
        // local slots, routes and cached neighbor rows at both endpoints.
        double edge = crossings[a]+crossings[b];
        double recurring = tasks + 2*slots + 3*bytes/8 + 64*edge;
        if (!change)
            return recurring;
        int lo = max(a, old[rank]), hi = min(b, old[rank+1]);
        double retained = lo < hi ? particles[hi]-particles[lo] : 0;
        double moved = (particles[old[rank+1]]-particles[old[rank]])+owned-2*retained;
        // Amortize send + receive records and one full list search over
        // the next interval. Estimate candidates by their sampled density.
        double rebuild = snapshot ? 6*owned+0.75*candidatesPerWork*tasks : 0;
        return recurring+(12*moved+rebuild)/interval;
    }

    double maximum(const vector<int>& cuts, bool change) const {
        double result = 0;
        for (int r = 0; r < int(cuts.size())-1; r++)
            result = max(result, score(r, cuts[r], cuts[r+1], change));
        return result;
    }

    // Bound each search to one uniform slab in each direction. Center
    // a new cut on its minimum-cost plateau to leave room for drift.
    void refine(vector<int>& cuts, double workLimit) const {
        for (int direction : {1, -1}) {
            int last = int(cuts.size())-1;
            for (int i = direction == 1 ? 1 : last-1; i > 0 && i < last; i += direction) {
                int a = cuts[i-1], b = cuts[i+1];
                auto cost = [&](int x) {
                    double left = score(i-1, a, x, true), right = score(i, x, b, true);
                    return make_pair(max(left, right), left+right);
                };
                auto best = cost(cuts[i]);
                int first = -1, lastBest = -1;
                int lo = max(a+1, cuts[i]-MpiLoadBalance::binsPerRank);
                int hi = min(b-1, cuts[i]+MpiLoadBalance::binsPerRank);
                for (int x = lo; x <= hi; x++) {
                    if (work[x]-work[a] > workLimit || work[b]-work[x] > workLimit)
                        continue;
                    auto value = cost(x);
                    if (value < best) {
                        first = lastBest = x;
                        best = value;
                    }
                    else if (value == best && x == lastBest+1)
                        lastBest = x;
                }
                // Small gains do not justify moving away from the original
                // work median given the spatial resolution of the estimates.
                if (first >= 0 && best.first <= 0.97*cost(cuts[i]).first)
                    cuts[i] = first+(lastBest-first)/2;
            }
        }
    }
};
}

int MpiLoadBalance::parseInterval(const string& value) {
    int n = 0;
    auto end = value.data()+value.size();
    auto result = from_chars(value.data(), end, n);
    return (result.ec == errc() && result.ptr == end && n > 0) ? n : 0;
}

void MpiLoadBalance::initialize(MpiCpuData& data, const string& selection, int steps) {
    mode = selection;
    costAware = mode == "CommunicationAware";
    interval = steps;
    intervalText = to_string(steps);
    if (selection != "Off" && data.size > 1) {
        if (data.size > (numeric_limits<int>::max()-1)/binsPerRank/(costAware ? 3 : 1))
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

void MpiLoadBalance::beginForce(const MpiCpuData& data, bool nonbonded) {
    // Each force request starts a fresh sample. Only the Verlet kernel
    // advances the cadence, so getState() cannot trigger a repartition.
    sampling = active() && age == interval-1 && (mode == "PairWork" || costAware);
    sampleList = costAware && sampling && nonbonded;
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

bool MpiLoadBalance::update(MpiCpuData& data, double dt) {
    if (!active() || ++age != interval)
        return false;
    age = 0;
    double start = data.profile.enabled ? MPI_Wtime() : 0;
    // Bin post-integration coordinates. Charge the work just consumed to
    // the particle that would own each task after normal migration.
    // Pack all histograms and the sampled candidate total into the same
    // collective. Other policies keep their original payload.
    const int bins = cuts.back();
    vector<Weight> prefix(costAware ? 3*bins+2 : bins+1);
    vector<long long> delta(costAware ? bins+1 : 0);
    if (sampleList)
        prefix.back() = data.neighbors->getPairs().size();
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
        if (costAware) {
            prefix[bins+1+bin]++;
            // Count crossed bin boundaries in O(1) with a difference
            // array. Bound extrapolation to 64 steps and a single period.
            double shift = data.owned[i].velocity[0]*dt*(8*min(8, interval))/length;
            double position = x/length+clamp(shift, -1.0, 1.0);
            long long end = (long long) floor(position*bins);
            long long lo = min<long long>(bin, end)+1, hi = max<long long>(bin, end)+1;
            if (lo < hi) {
                int start = int((lo+bins)%bins);
                int count = int(min<long long>(bins, hi-lo));
                delta[start]++;
                if (count > bins-start) {
                    delta[0]++;
                    delta[bins]--;
                    delta[count-(bins-start)]--;
                }
                else
                    delta[start+count]--;
            }
        }
    }
    if (costAware) {
        long long sum = 0;
        for (int i = 0; i < bins; i++)
            prefix[2*bins+1+i] = (sum += delta[i]);
    }
    sampling = false;
    data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, prefix.data()+1,
                      int(prefix.size()-1), MPI_UNSIGNED_LONG_LONG, MPI_SUM, data.comm);
    partial_sum(prefix.begin(), prefix.begin()+bins+1, prefix.begin());
    Weight before = peak(prefix, cuts), after = before;
    // Rank zero decides. A single broadcast makes the change collective
    // even on heterogeneous hosts with different floating point behavior.
    vector<int> proposal(cuts.size(), 0);
    if (!data.rank && double(before)*data.size > 1.2*prefix[bins]) {
        proposal.back() = cuts.back();
        split(prefix, proposal, 0, data.size);
        if (costAware) {
            vector<Weight> counts(bins+1);
            partial_sum(prefix.begin()+bins+1, prefix.begin()+2*bins+1, counts.begin()+1);
            vector<Weight> crossings(prefix.begin()+2*bins+1, prefix.end()-1);
            crossings.push_back(crossings.front());
            int snapshot = 0, list = 0;
            if (sampleList) {
                snapshot = int(ceil(data.neighbors->getSnapshotRadius()/length*bins));
                list = int(ceil(data.neighbors->getListRadius()/length*bins));
            }
            DomainCost cost{prefix, counts, crossings, cuts, snapshot, list, interval, double(prefix.back())/prefix[bins]};
            cost.refine(proposal, 0.9*before);
            if (cost.maximum(proposal, true) > 0.95*cost.maximum(cuts, false))
                proposal.back() = 0;
        }
        if (proposal.back() && peak(prefix, proposal) > 0.9*before)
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
    d.imbalanceBefore = double(before)*data.size/prefix[bins];
    d.imbalanceAfter = double(after)*data.size/prefix[bins];
    if (data.profile.enabled) {
        auto& p = data.profile;
        if (p.balanceChecks == 0) {
            p.firstImbalance = d.imbalanceBefore;
            p.firstPrediction = d.imbalanceAfter;
        }
        p.balanceChecks++;
        p.balanceInputBytes += (prefix.size()-1)*sizeof(Weight);
        p.rebalances += changed;
        p.balanceSeconds += MPI_Wtime()-start;
    }
    return changed;
}
