"""Compare a full simulator run with the verified aggregates."""
import argparse
import json
import math
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path,nargs="?",default=Path("results"))
    path=ap.parse_args().folder
    for table in ("S6","S7"):
        expected=json.loads(Path(__file__).with_name("expected_"+table+".json").read_text())
        got=json.loads((path/(table+".json")).read_text())
        if len(got)!=len(expected):
            raise ValueError("Unexpected number of conditions")
        for a,b in zip(expected,got):
            if a.keys()!=b.keys():
                raise ValueError("Unexpected columns")
            for key,value in a.items():
                if isinstance(value,str):
                    match=value==b[key]
                else:
                    match=math.isclose(value,b[key],rel_tol=0,abs_tol=1e-10)
                if not match:
                    raise ValueError((table,a["condition"],key,value,b[key]))
        print(table,"PASS",len(got),"conditions")
if __name__=="__main__":
    main()

