"""Legacy alias (untracked, temporary): candidate_groups.py was merged into cryo_utils.py / decode.py. Delete once no running job uses it"""
from cryo_utils import *

if __name__ == "__main__":
    import sys
    import decode
    if sys.argv[1:2] == ["decode"]:
        del sys.argv[1]
    decode.main()
