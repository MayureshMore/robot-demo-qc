"""Write results/eval/: judge setups, rule checks and label agreement (demo_qc.evaluate).

    python scripts/evaluate.py --scan <scan of the sample>

Takes the same options as `demo-qc evaluate`. Then copy the tables into the README:

    python scripts/update_readme.py
"""

import sys

from demo_qc.cli import main

if __name__ == "__main__":
    sys.exit(main(["evaluate", *sys.argv[1:]]))
