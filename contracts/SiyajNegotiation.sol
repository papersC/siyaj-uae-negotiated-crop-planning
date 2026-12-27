// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title SiyajNegotiation
/// @notice Negotiation, ratification and seasonal settlement of a four-season
/// planting plan for twelve neighbouring farms.
contract SiyajNegotiation {
    uint256 public constant N = 12;
    uint256 public constant T = 4;
    uint256 public constant K = 5;
    uint256 public constant BUDGET = 900;
    uint256 public constant MAX_ROUNDS = 4;
    uint256 public constant ESCALATION = 20;
    uint256 public constant PEST_TOLERANCE = 8;
    uint256 public constant MIN_QUORUM = 8;
    uint256 public constant UNIT = 1e12;

    enum State { Open, Voting, Fallback, Accommodation, AccommodationVoting, Ratified, Cancelled, Closed }
    State public state;

    address public immutable agency;
    address public immutable inspector;
    uint256 public immutable votingPeriod;
    uint256 public deadline;

    address[12] public farmers;
    mapping(address => uint256) public farmerIdPlusOne;
    mapping(address => uint256) public credit;

    uint8[240] public margins;
    uint16[240] public water;
    uint16[4] public quota;
    uint8[4] public foodMin;
    uint8[60] public initExposure;
    bytes public referencePlan;

    bytes public plan;
    uint256[12] public compensation;
    uint256[12] public levy;
    uint256[12] public deposited;
    uint256[12] public bonus;
    uint256[12] public roundBonus;
    int256[12] public floorNet;
    bool[12] public floorActive;
    bool[12] public locked;
    bool[12] public participant;
    bool[12] public voted;
    bool[12] public accepted;
    bool[12] public fallbackDeclared;
    bytes public fallbackPlan;
    int8[12] public counterSeason;
    uint8[12] public counterCrop;

    uint256 public round;
    uint256 public settledSeasons;
    uint256 public totalPaid;
    uint256 public totalForfeited;
    bool private inWithdrawal;

    event Proposed(uint256 indexed round, bytes plan, uint256 subsidy, bool accommodation);
    event Voted(uint256 indexed round, uint256 indexed farm, bool accept, int8 season, uint8 crop);
    event RoundClosed(uint256 indexed round, uint256 acceptances);
    event Ratified(bytes finalPlan, uint256 participants, uint256 subsidy);
    event Cancelled();
    event SeasonSettled(uint256 indexed season, uint256 paid, uint256 forfeited);

    struct Config {
        address inspector;
        address[12] farmers;
        uint8[240] margins;
        uint16[240] water;
        uint16[4] quota;
        uint8[4] foodMin;
        uint8[60] initExposure;
        bytes referencePlan;
        uint256 votingPeriod;
    }

    constructor(Config memory cfg) payable {
        require(msg.value == BUDGET * UNIT, "fund budget");
        require(cfg.inspector != address(0), "inspector");
        require(cfg.votingPeriod > 0, "period");
        agency = msg.sender;
        inspector = cfg.inspector;
        votingPeriod = cfg.votingPeriod;
        _checkPlan(cfg.referencePlan);
        for (uint256 i = 0; i < N; i++) {
            address f = cfg.farmers[i];
            require(f != address(0) && farmerIdPlusOne[f] == 0, "farmer");
            farmers[i] = f;
            farmerIdPlusOne[f] = i + 1;
            counterSeason[i] = -1;
        }
        for (uint256 j = 0; j < N * T * K; j++) {
            margins[j] = cfg.margins[j];
            water[j] = cfg.water[j];
        }
        for (uint256 t = 0; t < T; t++) {
            quota[t] = cfg.quota[t];
            foodMin[t] = cfg.foodMin[t];
        }
        for (uint256 j = 0; j < N * K; j++) initExposure[j] = cfg.initExposure[j];
        referencePlan = cfg.referencePlan;
        fallbackPlan = new bytes(N * T);
        state = State.Open;
    }

    modifier onlyAgency() { require(msg.sender == agency, "agency only"); _; }

    function _checkPlan(bytes memory p) internal pure {
        require(p.length == N * T, "plan length");
        for (uint256 j = 0; j < N * T; j++) require(uint8(p[j]) < K, "crop");
    }

    function _farmer() internal view returns (uint256) {
        uint256 id = farmerIdPlusOne[msg.sender];
        require(id != 0, "not farmer");
        return id - 1;
    }

    function affinity(uint256 a, uint256 b) public pure returns (uint256) {
        if (a > b) { uint256 tmp = a; a = b; b = tmp; }
        if (a == b) return a >= 3 ? 8 : 10;
        if (a == 0 && b == 1) return 8;
        if (a <= 1 && b == 2) return 5;
        if (a <= 1 && b == 3) return 2;
        if (a <= 1 && b == 4) return 1;
        if (a == 2 && b == 3) return 3;
        if (a == 2 && b == 4) return 1;
        if (a == 3 && b == 4) return 2;
        revert("affinity");
    }

    function _rotation(uint256 a, uint256 b) internal pure returns (uint256) {
        if (a == b) return a >= 3 ? 10 : 12;
        if ((a == 0 && b == 1) || (a == 1 && b == 0)) return 8;
        return 0;
    }

    function _food(uint256 c) internal pure returns (uint256) {
        if (c == 0) return 10;
        if (c == 1 || c == 3) return 9;
        return 8;
    }

    function exposure(bytes memory p) public view returns (uint256[12] memory ex) {
        for (uint256 i = 0; i < N; i++) {
            for (uint256 t = 0; t < T; t++) {
                uint256 c = uint8(p[i * T + t]);
                if (t == 0) ex[i] += initExposure[i * K + c];
                else ex[i] += affinity(uint8(p[i * T + t - 1]), c) / 2;
                if (i % 4 != 3) {
                    uint256 e = affinity(c, uint8(p[(i + 1) * T + t]));
                    ex[i] += e;
                    ex[i + 1] += e;
                }
                if (i + 4 < N) {
                    uint256 e = affinity(c, uint8(p[(i + 4) * T + t]));
                    ex[i] += e;
                    ex[i + 4] += e;
                }
            }
        }
    }

    function _returns2(bytes memory p) internal view returns (int256[12] memory r) {
        uint256[12] memory ex = exposure(p);
        for (uint256 i = 0; i < N; i++) {
            r[i] = -int256(ex[i]);
            for (uint256 t = 0; t < T; t++) {
                uint256 c = uint8(p[i * T + t]);
                r[i] += 2 * int256(uint256(margins[(i * T + t) * K + c]));
                if (t > 0) r[i] -= 2 * int256(_rotation(uint8(p[i * T + t - 1]), c));
            }
        }
    }

    function isFeasible(bytes memory p) public view returns (bool) {
        if (p.length != N * T) return false;
        for (uint256 t = 0; t < T; t++) {
            uint256 w;
            uint256 f;
            for (uint256 i = 0; i < N; i++) {
                uint256 c = uint8(p[i * T + t]);
                if (c >= K) return false;
                w += water[(i * T + t) * K + c];
                f += _food(c);
            }
            if (w > quota[t] || f < foodMin[t]) return false;
        }
        return true;
    }

    function _capLevies() internal {
        uint256 tc;
        uint256 tl;
        for (uint256 i = 0; i < N; i++) {
            tc += compensation[i];
            tl += levy[i];
        }
        if (tl > tc) {
            for (uint256 i = 0; i < N; i++) levy[i] = levy[i] * tc / tl;
        }
    }

    function _computeTransfers(bytes memory p, bool accommodation) internal {
        int256[12] memory r = _returns2(p);
        int256[12] memory r0 = _returns2(referencePlan);
        bytes memory refp = referencePlan;
        for (uint256 i = 0; i < N; i++) {
            int256 delta = r[i] - r0[i];
            uint256 loss = delta < 0 ? uint256(-delta + 1) / 2 : 0;
            uint256 gain = delta > 0 ? uint256(delta) / 2 : 0;
            int256 spill;
            uint256 changed;
            for (uint256 t = 0; t < T; t++) {
                uint256 c = uint8(p[i * T + t]);
                uint256 c0 = uint8(refp[i * T + t]);
                if (c != c0) changed++;
                if (i % 4 != 0) spill += _spill(c0, c, uint8(p[(i - 1) * T + t]));
                if (i % 4 != 3) spill += _spill(c0, c, uint8(p[(i + 1) * T + t]));
                if (i >= 4) spill += _spill(c0, c, uint8(p[(i - 4) * T + t]));
                if (i + 4 < N) spill += _spill(c0, c, uint8(p[(i + 4) * T + t]));
            }
            uint256 comp = loss + (spill > 0 ? uint256(spill) / 8 : 0) + 4 + 3 * changed;
            comp += accommodation ? roundBonus[i] : bonus[i];
            uint256 lev = gain / 4;
            if (floorActive[i]) {
                int256 net = int256(comp) - int256(lev);
                if (net < floorNet[i]) comp += uint256(floorNet[i] - net);
            }
            if (accommodation && !participant[i]) {
                comp = 0;
                lev = 0;
            }
            compensation[i] = comp;
            levy[i] = lev;
            if (!accommodation) roundBonus[i] = bonus[i];
        }
        _capLevies();
    }

    function _spill(uint256 c0, uint256 c, uint256 neighbour) internal pure returns (int256) {
        return int256(affinity(c0, neighbour)) - int256(affinity(c, neighbour));
    }

    function subsidy() public view returns (int256) {
        int256 s;
        for (uint256 i = 0; i < N; i++) s += int256(compensation[i]) - int256(levy[i]);
        return s;
    }

    function _refundDeposits() internal {
        for (uint256 i = 0; i < N; i++) {
            if (deposited[i] > 0) {
                credit[farmers[i]] += deposited[i];
                deposited[i] = 0;
            }
        }
    }

    function _resetVotes() internal {
        for (uint256 i = 0; i < N; i++) {
            voted[i] = false;
            accepted[i] = false;
            counterSeason[i] = -1;
            counterCrop[i] = 0;
        }
        deadline = block.timestamp + votingPeriod;
    }

    /// @notice Agency submits a plan; the contract checks constraints and commitments
    /// and calculates all transfers itself.
    function propose(bytes calldata p) external onlyAgency {
        require(state == State.Open, "not open");
        require(round < MAX_ROUNDS, "round limit");
        _checkPlan(p);
        require(isFeasible(p), "infeasible plan");
        bytes memory previous = plan;
        for (uint256 i = 0; i < N; i++) {
            if (locked[i]) {
                for (uint256 t = 0; t < T; t++) {
                    require(p[i * T + t] == previous[i * T + t], "locked farm changed");
                }
            }
        }
        _refundDeposits();
        _computeTransfers(p, false);
        int256 s = subsidy();
        require(s <= int256(BUDGET), "budget exceeded");
        plan = p;
        round++;
        _resetVotes();
        state = State.Voting;
        emit Proposed(round, p, uint256(s), false);
    }

    /// @notice Farmer accepts or rejects. Acceptance escrows the farmer's contribution.
    /// Rejection may include one seasonal counterproposal.
    function vote(bool accept, bool hasCounter, uint8 season, uint8 crop) external payable {
        uint256 i = _farmer();
        require(state == State.Voting || state == State.AccommodationVoting, "not voting");
        require(block.timestamp <= deadline, "deadline passed");
        require(!voted[i], "already voted");
        if (state == State.AccommodationVoting) require(participant[i], "not participant");
        if (accept) {
            require(msg.value == levy[i] * UNIT, "wrong contribution");
            require(!hasCounter, "counter on acceptance");
            deposited[i] = msg.value;
        } else {
            require(msg.value == 0, "no contribution");
        }
        voted[i] = true;
        accepted[i] = accept;
        if (hasCounter) {
            require(season < T && crop < K, "bad counter");
            counterSeason[i] = int8(season);
            counterCrop[i] = crop;
        }
        emit Voted(round, i, accept, counterSeason[i], counterCrop[i]);
    }

    function _allVoted() internal view returns (bool) {
        for (uint256 i = 0; i < N; i++) {
            if (state == State.AccommodationVoting && !participant[i]) continue;
            if (!voted[i]) return false;
        }
        return true;
    }

    function closeRound() external {
        require(state == State.Voting || state == State.AccommodationVoting, "not voting");
        require(_allVoted() || block.timestamp > deadline, "voting open");

        if (state == State.AccommodationVoting) {
            bool ok = true;
            for (uint256 i = 0; i < N; i++) {
                if (participant[i] && !accepted[i]) ok = false;
            }
            if (ok) _ratify(plan);
            else _cancel();
            return;
        }

        uint256 count;
        for (uint256 i = 0; i < N; i++) {
            if (accepted[i]) count++;
            locked[i] = accepted[i];
            floorActive[i] = accepted[i];
            floorNet[i] = int256(compensation[i]) - int256(levy[i]);
            if (!accepted[i]) bonus[i] += ESCALATION;
        }
        emit RoundClosed(round, count);
        if (count == N) {
            for (uint256 i = 0; i < N; i++) participant[i] = true;
            _ratify(plan);
        } else if (round == MAX_ROUNDS) {
            state = State.Fallback;
            deadline = block.timestamp + votingPeriod;
        } else {
            state = State.Open;
        }
    }

    /// @notice End negotiation early if the agency cannot produce another admissible plan.
    function endNegotiation() external onlyAgency {
        require(state == State.Open, "not open");
        if (round == 0) _cancel();
        else {
            state = State.Fallback;
            deadline = block.timestamp + votingPeriod;
        }
    }

    function declareFallback(bytes calldata farmPlan) external {
        uint256 i = _farmer();
        require(state == State.Fallback, "not fallback");
        require(!accepted[i], "accepted farmer");
        require(!fallbackDeclared[i], "already declared");
        require(block.timestamp <= deadline, "deadline passed");
        require(farmPlan.length == T, "fallback length");
        bytes memory f = fallbackPlan;
        for (uint256 t = 0; t < T; t++) {
            require(uint8(farmPlan[t]) < K, "crop");
            f[i * T + t] = farmPlan[t];
        }
        fallbackPlan = f;
        fallbackDeclared[i] = true;
    }

    /// @notice Assemble accepted schedules and declared fallbacks. Farmers whose pest
    /// exposure rises beyond the tolerance are released from their conditional consent.
    function finalizePartial() external {
        require(state == State.Fallback, "not fallback");
        for (uint256 i = 0; i < N; i++) {
            if (!accepted[i] && !fallbackDeclared[i]) {
                if (block.timestamp > deadline) {
                    _cancel();
                    return;
                }
                revert("fallback missing");
            }
        }

        bytes memory p = plan;
        bytes memory f = fallbackPlan;
        uint256[12] memory promised = exposure(p);
        bool[12] memory active;
        for (uint256 i = 0; i < N; i++) active[i] = accepted[i];

        bytes memory mixed = new bytes(N * T);
        bool changed = true;
        while (changed) {
            changed = false;
            for (uint256 i = 0; i < N; i++) {
                for (uint256 t = 0; t < T; t++) {
                    mixed[i * T + t] = active[i] ? p[i * T + t] : f[i * T + t];
                }
            }
            uint256[12] memory ex = exposure(mixed);
            for (uint256 i = 0; i < N; i++) {
                if (active[i] && ex[i] > promised[i] + PEST_TOLERANCE) {
                    active[i] = false;
                    changed = true;
                }
            }
        }
        for (uint256 i = 0; i < N; i++) {
            for (uint256 t = 0; t < T; t++) {
                mixed[i * T + t] = active[i] ? p[i * T + t] : f[i * T + t];
            }
        }

        uint256 count;
        uint256 originalCount;
        for (uint256 i = 0; i < N; i++) {
            if (active[i]) count++;
            if (accepted[i]) originalCount++;
        }

        // Preserve original offers in case direct partial ratification fails.
        uint256[12] memory oldComp = compensation;
        uint256[12] memory oldLevy = levy;
        for (uint256 i = 0; i < N; i++) {
            if (!active[i]) {
                compensation[i] = 0;
                levy[i] = 0;
            }
        }
        _capLevies();

        if (count >= MIN_QUORUM && isFeasible(mixed) && subsidy() <= int256(BUDGET)) {
            for (uint256 i = 0; i < N; i++) {
                participant[i] = active[i];
                uint256 required = levy[i] * UNIT;
                require(deposited[i] >= required, "deposit");
                if (deposited[i] > required) {
                    credit[farmers[i]] += deposited[i] - required;
                    deposited[i] = required;
                }
            }
            _ratify(mixed);
            return;
        }

        compensation = oldComp;
        levy = oldLevy;
        _refundDeposits();
        if (originalCount >= MIN_QUORUM) {
            for (uint256 i = 0; i < N; i++) {
                participant[i] = accepted[i];
                floorActive[i] = accepted[i];
            }
            state = State.Accommodation;
        } else {
            _cancel();
        }
    }

    /// @notice Replan participating farms around the fallback schedules of dissenters.
    function proposeAccommodation(bytes calldata p) external onlyAgency {
        require(state == State.Accommodation, "not accommodation");
        _checkPlan(p);
        require(isFeasible(p), "infeasible plan");
        bytes memory f = fallbackPlan;
        for (uint256 i = 0; i < N; i++) {
            if (!participant[i]) {
                for (uint256 t = 0; t < T; t++) require(p[i * T + t] == f[i * T + t], "dissenter changed");
            }
        }
        _computeTransfers(p, true);
        int256 s = subsidy();
        require(s <= int256(BUDGET), "budget exceeded");
        plan = p;
        _resetVotes();
        state = State.AccommodationVoting;
        emit Proposed(round + 1, p, uint256(s), true);
    }

    function cancelAccommodation() external onlyAgency {
        require(state == State.Accommodation, "not accommodation");
        _cancel();
    }

    function _ratify(bytes memory p) internal {
        plan = p;
        state = State.Ratified;
        uint256 count;
        for (uint256 i = 0; i < N; i++) if (participant[i]) count++;
        emit Ratified(p, count, uint256(subsidy()));
    }

    function _cancel() internal {
        _refundDeposits();
        credit[agency] += BUDGET * UNIT;
        state = State.Cancelled;
        emit Cancelled();
    }

    /// @notice Inspector reports observed planting. Compliant participants receive
    /// the seasonal instalment; noncompliant instalments return to the agency.
    function settleSeason(bytes calldata observed) external {
        require(msg.sender == inspector, "inspector only");
        require(state == State.Ratified, "not ratified");
        require(observed.length == N, "observed length");
        uint256 t = settledSeasons;
        require(t < T, "all settled");
        bytes memory p = plan;
        uint256 paid;
        uint256 forfeited;
        for (uint256 i = 0; i < N; i++) {
            require(uint8(observed[i]) < K, "crop");
            if (participant[i]) {
                uint256 amount = compensation[i] / T;
                if (t == T - 1) amount += compensation[i] % T;
                amount *= UNIT;
                if (observed[i] == p[i * T + t]) {
                    credit[farmers[i]] += amount;
                    paid += amount;
                } else {
                    credit[agency] += amount;
                    forfeited += amount;
                }
            }
        }
        settledSeasons = t + 1;
        totalPaid += paid;
        totalForfeited += forfeited;
        if (t + 1 == T) {
            int256 s = subsidy();
            credit[agency] += (BUDGET - uint256(s)) * UNIT;
            state = State.Closed;
        }
        emit SeasonSettled(t, paid, forfeited);
    }

    function withdraw() external {
        require(!inWithdrawal, "reentrant");
        uint256 amount = credit[msg.sender];
        require(amount > 0, "nothing to withdraw");
        credit[msg.sender] = 0;
        inWithdrawal = true;
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "transfer failed");
        inWithdrawal = false;
    }

    function getTerms() external view returns (
        uint256[12] memory comp,
        uint256[12] memory lev,
        bool[12] memory active
    ) {
        return (compensation, levy, participant);
    }
}
