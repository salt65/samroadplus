import numpy as np
import os
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--dir", type=str)

args = parser.parse_args()

apls = []
name_list = os.listdir(f"../{args.dir}/results/apls")
name_list.sort()
for file_name in name_list:
    #print("apls:", file_name)
    if not file_name.endswith(".txt"):
        continue
    try:
        with open(f"../{args.dir}/results/apls/{file_name}") as f:
            lines = f.readlines()
        print(file_name, lines[0].split(" ")[-1][:-2])
        apls.append(float(lines[0].split(" ")[-1][:-2]))
    except Exception as e:
        print("error:", e)
        break

if len(apls) == 0:
    print("apls list is empty, exiting")
    sys.exit()

print("APLS", np.mean(apls))
dump_path = f"../{args.dir}/score/apls.json"
dump_dir = os.path.dirname(dump_path)
if not os.path.exists(dump_dir):
    os.makedirs(dump_dir)
with open(dump_path, "w") as jf:
    json.dump({"apls": apls, "final_APLS": np.mean(apls)}, jf)
