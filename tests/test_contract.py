"""Functional tests for landscape constraints and the Solidity negotiation contract."""
import os, sys, unittest
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chain import *
from negotiate import *

class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chain = LocalChain()
        cls.inst = make_instance(np.random.default_rng(123), split="val")
        cls.plan = local_search(cls.inst, repair(cls.inst, cls.inst["ref"]))
        assert feasible(cls.inst, cls.plan)

    def setUp(self):
        self.c = self.chain.deploy(self.inst)
        self.f = self.c.functions

    def reject(self, fn, sender=None, value=0):
        sender = self.chain.agency if sender is None else sender
        before = self.chain.w3.eth.get_block("latest").number
        try:
            tx = fn.transact({"from": sender, "value": value, "gas": 30_000_000})
        except Exception:
            return
        rec = self.chain.w3.eth.wait_for_transaction_receipt(tx)
        self.assertEqual(rec.status, 0, "expected transaction to revert")

    def propose(self):
        self.chain.send("propose", self.f.propose(pack(self.plan)))

    def vote_all(self, accepted):
        _, levy, _ = self.f.getTerms().call()
        for i in range(N):
            a = bool(accepted[i])
            self.chain.send("vote", self.f.vote(a, not a, 0, 0),
                            sender=self.chain.farmers[i], value=levy[i]*UNIT if a else 0)
        self.chain.send("closeRound", self.f.closeRound())

    def test_only_agency_proposes(self):
        self.reject(self.f.propose(pack(self.plan)), sender=self.chain.farmers[0])

    def test_infeasible_plan_rejected(self):
        x = np.zeros((N, T), dtype=np.int64)  # all tomato
        self.assertFalse(feasible(self.inst, x))
        self.reject(self.f.propose(pack(x)))

    def test_invalid_crop_rejected(self):
        p = bytearray(pack(self.plan)); p[0] = 9
        self.reject(self.f.propose(bytes(p)))

    def test_terms_match_python(self):
        self.propose()
        comp, levy, _ = self.f.getTerms().call()
        c, l = transfers(self.inst, self.plan)
        np.testing.assert_array_equal(comp, c)
        np.testing.assert_array_equal(levy, l)

    def test_vote_access_and_duplicate(self):
        self.propose()
        self.reject(self.f.vote(False, False, 0, 0), sender=self.chain.outsider)
        self.chain.send("vote", self.f.vote(False, False, 0, 0), sender=self.chain.farmers[0])
        self.reject(self.f.vote(False, False, 0, 0), sender=self.chain.farmers[0])
        self.reject(self.f.closeRound())

    def test_wrong_contribution_rejected(self):
        self.propose()
        _, levy, _ = self.f.getTerms().call()
        self.reject(self.f.vote(True, False, 0, 0), sender=self.chain.farmers[0],
                    value=(levy[0]+1)*UNIT)

    def test_locked_commitment_and_escalation(self):
        self.propose()
        acc = np.zeros(N, bool); acc[0] = True
        self.vote_all(acc)
        self.assertTrue(self.f.locked(0).call())
        self.assertEqual(self.f.bonus(1).call(), ESCALATION)
        x = self.plan.copy()
        # Find a feasible alternative that changes the locked farm.
        found = False
        for k in range(K):
            if k == self.plan[0, 0]: continue
            x = self.plan.copy(); x[0, 0] = k
            x = repair(self.inst, x, locked=np.pad(np.ones((1,T),bool), ((0,N-1),(0,0))))
            if feasible(self.inst, x):
                found = True; break
        self.assertTrue(found)
        self.reject(self.f.propose(pack(x)))
        self.assertEqual(bytes(self.f.plan().call()), pack(self.plan))

    def test_unanimous_settlement_and_forfeiture(self):
        self.propose()
        self.vote_all(np.ones(N, bool))
        self.assertEqual(self.chain.state(self.c), "Ratified")
        comp, levy, _ = self.f.getTerms().call()
        self.reject(self.f.settleSeason(pack(self.plan[:,0])), sender=self.chain.farmers[0])
        for t in range(T):
            obs = self.plan[:,t].copy()
            if t == 0: obs[0] = (obs[0]+1) % K
            self.chain.send("settleSeason", self.f.settleSeason(pack(obs)), sender=self.chain.inspector)
        self.assertEqual(self.chain.state(self.c), "Closed")
        self.assertEqual(self.f.totalForfeited().call(), (comp[0]//T)*UNIT)
        self.assertEqual(self.f.credit(self.chain.farmers[1]).call(), comp[1]*UNIT)
        credits = sum(self.f.credit(a).call() for a in [self.chain.agency]+self.chain.farmers)
        self.assertEqual(credits, self.chain.w3.eth.get_balance(self.c.address))
        self.reject(self.f.settleSeason(pack(self.plan[:,0])), sender=self.chain.inspector)

    def test_cancel_refunds(self):
        self.propose()
        self.vote_all(np.zeros(N,bool))
        self.chain.send("endNegotiation", self.f.endNegotiation())
        outside = individual_plan(self.inst, private=True)
        for i in range(N):
            self.chain.send("declareFallback", self.f.declareFallback(pack(outside[i])),
                            sender=self.chain.farmers[i])
        self.chain.send("finalizePartial", self.f.finalizePartial())
        self.assertEqual(self.chain.state(self.c), "Cancelled")
        self.assertEqual(self.f.credit(self.chain.agency).call(), BUDGET*UNIT)

    def test_timeout(self):
        self.propose()
        self.chain.tester.time_travel(self.chain.w3.eth.get_block("latest").timestamp + 86401)
        self.chain.tester.mine_block()
        self.reject(self.f.vote(False,False,0,0), sender=self.chain.farmers[0])
        self.chain.send("closeRound", self.f.closeRound())
        self.assertEqual(self.chain.state(self.c), "Open")
        self.assertFalse(self.f.locked(0).call())

    def test_partial_or_accommodation(self):
        self.propose()
        acc = np.ones(N,bool); acc[-1] = False
        self.vote_all(acc)
        self.chain.send("endNegotiation", self.f.endNegotiation())
        # Use the same schedule as fallback for the dissenter: mixed plan is feasible.
        self.chain.send("declareFallback", self.f.declareFallback(pack(self.plan[-1])),
                        sender=self.chain.farmers[-1])
        self.chain.send("finalizePartial", self.f.finalizePartial())
        self.assertEqual(self.chain.state(self.c), "Ratified")
        comp, levy, active = self.f.getTerms().call()
        self.assertFalse(active[-1])
        self.assertEqual(comp[-1], 0)
        self.assertEqual(levy[-1], 0)

    def test_accommodation_path(self):
        self.propose()
        acc = np.ones(N,bool); acc[-3:] = False
        self.vote_all(acc)
        self.chain.send("endNegotiation", self.f.endNegotiation())
        for i in range(N-3,N):
            self.chain.send("declareFallback", self.f.declareFallback(pack(np.zeros(T,int))),
                            sender=self.chain.farmers[i])
        self.chain.send("finalizePartial", self.f.finalizePartial())
        state = self.chain.state(self.c)
        if state == "Ratified":
            self.skipTest("Mixed plan happened to be feasible.")
        self.assertEqual(state, "Accommodation")
        # An accommodation plan must preserve dissenters' declared crops.
        self.reject(self.f.proposeAccommodation(pack(np.full((N,T),4))))
        self.chain.send("cancelAccommodation", self.f.cancelAccommodation())
        self.assertEqual(self.chain.state(self.c), "Cancelled")

if __name__ == "__main__":
    unittest.main(verbosity=2)
