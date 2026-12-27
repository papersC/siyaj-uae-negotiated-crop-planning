"""Compile and execute SiyajNegotiation on a local py-evm test chain."""
import os, sys, json, shutil, subprocess, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from landscape import *
from web3 import Web3
from eth_tester import EthereumTester, PyEVMBackend

UNIT = 10**12
STATES = ["Open", "Voting", "Fallback", "Accommodation", "AccommodationVoting", "Ratified", "Cancelled", "Closed"]
_artifact = None

def compile_contract():
    global _artifact
    if _artifact is not None:
        return _artifact
    source = (ROOT / "contracts" / "SiyajNegotiation.sol").read_text()
    solc = os.environ.get("SOLC") or shutil.which("solc") or str(Path.home() / ".solcx" / "solc-v0.8.24")
    if not Path(solc).exists():
        raise FileNotFoundError("Solidity compiler not found. Install solc 0.8.24 or set SOLC.")
    inp = {
        "language": "Solidity",
        "sources": {"SiyajNegotiation.sol": {"content": source}},
        "settings": {"optimizer": {"enabled": True, "runs": 200}, "viaIR": True,
                     "outputSelection": {"*": {"*": ["abi", "evm.bytecode.object"]}}}
    }
    p = subprocess.run([solc, "--standard-json"], input=json.dumps(inp), text=True, capture_output=True, check=True)
    out = json.loads(p.stdout)
    errors = [e for e in out.get("errors", []) if e.get("severity") == "error"]
    if errors:
        raise RuntimeError(" | ".join(e["formattedMessage"] for e in errors))
    c = out["contracts"]["SiyajNegotiation.sol"]["SiyajNegotiation"]
    _artifact = dict(abi=c["abi"], bytecode=c["evm"]["bytecode"]["object"])
    return _artifact

def pack(x):
    return bytes(np.asarray(x, dtype=np.uint8).ravel().tolist())

class LocalChain:
    def __init__(self):
        backend = PyEVMBackend()
        backend.reset_to_genesis(num_accounts=15)
        self.tester = EthereumTester(backend=backend)
        self.w3 = Web3(Web3.EthereumTesterProvider(self.tester))
        acc = self.w3.eth.accounts
        self.agency = acc[0]
        self.inspector = acc[1]
        self.farmers = list(acc[2:14])
        self.outsider = acc[14]
        self.gas = []

    def send(self, label, fn, sender=None, value=0):
        sender = self.agency if sender is None else sender
        tx = fn.transact({"from": sender, "value": int(value), "gas": 30_000_000})
        rec = self.w3.eth.wait_for_transaction_receipt(tx)
        if rec.status != 1:
            raise RuntimeError(f"transaction failed: {label}")
        self.gas.append(dict(operation=label, gas=int(rec.gasUsed)))
        return rec

    def deploy(self, inst):
        art = compile_contract()
        cfg = (
            self.inspector,
            self.farmers,
            inst["margin"].astype(int).ravel().tolist(),
            inst["water"].astype(int).ravel().tolist(),
            inst["quota"].astype(int).tolist(),
            inst["food_min"].astype(int).tolist(),
            (inst["init"] // 10).astype(int).ravel().tolist(),
            pack(inst["ref"]),
            86400,
        )
        factory = self.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        rec = self.send("deploy", factory.constructor(cfg), value=900 * UNIT)
        return self.w3.eth.contract(address=rec.contractAddress, abi=art["abi"])

    def state(self, c):
        return STATES[c.functions.state().call()]

def replay(chain, inst, res, noncompliant=None):
    """Replay a simulated negotiation on chain and verify every transferred amount."""
    start_gas = len(chain.gas)
    t0 = time.perf_counter()
    c = chain.deploy(inst)
    f = c.functions
    history = [h for h in res["history"] if h["proposed"]]

    for h in history:
        x = np.array(h["plan"], dtype=np.int64)
        if h.get("accommodation"):
            chain.send("proposeAccommodation", f.proposeAccommodation(pack(x)))
        else:
            chain.send("propose", f.propose(pack(x)))
        comp, levy, _ = f.getTerms().call()
        assert list(comp) == list(h["comp"]), ("compensation mismatch", list(comp), h["comp"])
        assert list(levy) == list(h["levy"]), ("levy mismatch", list(levy), h["levy"])

        for i in range(N):
            if h.get("accommodation") and h["locked"][i]:
                continue
            acc = bool(h["accepted"][i])
            cp = h["counters"].get(str(i), h["counters"].get(i))
            has = (not acc) and cp is not None
            season, crop = (int(cp[0]), int(cp[1])) if has else (0, 0)
            chain.send("voteAccept" if acc else "voteReject",
                       f.vote(acc, has, season, crop), sender=chain.farmers[i],
                       value=int(levy[i]) * UNIT if acc else 0)
        chain.send("closeRound", f.closeRound())

        if not h.get("accommodation") and chain.state(c) == "Open":
            # If the simulation stopped before exhausting rounds, close negotiation.
            idx = history.index(h)
            if idx == len(history) - 1:
                chain.send("endNegotiation", f.endNegotiation())

        if chain.state(c) == "Fallback":
            for i in range(N):
                if not h["accepted"][i]:
                    chain.send("declareFallback", f.declareFallback(pack(res["outside"][i])),
                               sender=chain.farmers[i])
            chain.send("finalizePartial", f.finalizePartial())

    if not history:
        chain.send("endNegotiation", f.endNegotiation())
    if chain.state(c) == "Accommodation":
        chain.send("cancelAccommodation", f.cancelAccommodation())

    st = chain.state(c)
    if res["status"] == "cancelled":
        assert st == "Cancelled", st
    else:
        assert st == "Ratified", st
        assert bytes(f.plan().call()) == pack(res["plan"])
        comp, levy, active = f.getTerms().call()
        assert list(comp) == list(res["comp"]), (list(comp), list(res["comp"]))
        assert list(levy) == list(res["levy"]), (list(levy), list(res["levy"]))
        assert list(active) == list(res["active"])
        for t in range(T):
            obs = np.array(res["plan"][:, t], dtype=np.int64).copy()
            if noncompliant is not None and t == 0:
                obs[noncompliant] = (obs[noncompliant] + 1) % K
            chain.send("settleSeason", f.settleSeason(pack(obs)), sender=chain.inspector)
        assert chain.state(c) == "Closed"

    # All funds must be fully accounted for in withdrawal credits.
    credits = sum(f.credit(a).call() for a in [chain.agency] + chain.farmers)
    assert credits == chain.w3.eth.get_balance(c.address), (credits, chain.w3.eth.get_balance(c.address))

    for a in [chain.agency] + chain.farmers:
        if f.credit(a).call() > 0:
            chain.send("withdraw", f.withdraw(), sender=a)
    assert chain.w3.eth.get_balance(c.address) == 0

    gas = chain.gas[start_gas:]
    return dict(status=res["status"], final_state=chain.state(c),
                total_gas=int(sum(g["gas"] for g in gas)),
                deployment_gas=int(gas[0]["gas"]),
                transactions=len(gas), seconds=time.perf_counter()-t0, gas=gas)
