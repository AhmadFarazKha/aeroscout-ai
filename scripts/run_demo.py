"""Run the full AeroScout AI demo (charts + report.json into outputs/)."""
import sys
sys.path.insert(0, ".")
from aeroscout.cli import main
if __name__ == "__main__":
    sys.exit(main(["demo", "--seed", "42"]))
