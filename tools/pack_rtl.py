import os

# 以腳本自身位置為基準，自動找到專案根目錄
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

rtl_dir = os.path.join(project_root, "rtl")
output_file = os.path.join(project_root, "all_rtl_bundle.txt")

with open(output_file, "w", encoding="utf-8") as outfile:
    for filename in sorted(os.listdir(rtl_dir)):
        if filename.endswith(".sv") or filename.endswith(".v"):
            filepath = os.path.join(rtl_dir, filename)
            outfile.write(f"\n{'='*60}\n")
            outfile.write(f"// File: {filename}\n")
            outfile.write(f"{'='*60}\n\n")
            with open(filepath, "r", encoding="utf-8") as infile:
                outfile.write(infile.read())
            outfile.write("\n")

print(f"RTL 全部模組已打包至: {output_file}")