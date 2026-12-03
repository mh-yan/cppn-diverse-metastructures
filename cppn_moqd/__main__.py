"""Command line entry point.

    python -m cppn_moqd sym4         metamaterial, p4mm symmetry
    python -m cppn_moqd sym_rotate   metamaterial, p4 symmetry
    python -m cppn_moqd thermo       thermoelastic structure

The mode is passed to run.py through the environment variables TASK and SYM_MODE, which the worker processes inherit.
All other settings are environment variables as well; scripts/run_metamaterial.sh and scripts/run_thermo.sh set them.
"""
import os
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    if len(sys.argv) > 1:
        if sys.argv[1].strip().lower() == "thermo":
            os.environ["TASK"] = "thermo"
        else:
            os.environ["SYM_MODE"] = sys.argv[1]
    from cppn_moqd import run

    run.main()
