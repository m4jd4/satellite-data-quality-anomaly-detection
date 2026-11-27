import re

files = [
"MOD11A2.061_LST_Day_1km_doy2004361000000_aid0001.tif",
"MOD11A2.061_QC_Day_doy2004361000000_aid0001.tif"
]

for f in files:
    match = re.search(r'doy(\d{4})(\d{3})', f)
    print(f)
    print(match.groups() if match else "NO MATCH")
