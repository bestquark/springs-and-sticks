"""pytest wrapper: every check in verify_tlb_sympy.py must pass.  Run: pytest tlb_proof/test_tlb_proof.py -q"""
import importlib.util, os, sys, io, contextlib, pytest

HERE = os.path.dirname(os.path.abspath(__file__))

def _run():
    spec = importlib.util.spec_from_file_location('verify_tlb_sympy', os.path.join(HERE, 'verify_tlb_sympy.py'))
    mod = importlib.util.module_from_spec(spec)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            spec.loader.exec_module(mod)
        except SystemExit:
            pass
    return mod.RESULTS, buf.getvalue()

RESULTS, LOG = _run()

@pytest.mark.parametrize('name,ok,detail', RESULTS, ids=[r[0][:60] for r in RESULTS])
def test_check(name, ok, detail):
    assert ok, f'{name} {detail}'

def test_count():
    assert len(RESULTS) >= 45
