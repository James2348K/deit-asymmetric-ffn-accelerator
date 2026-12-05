# ==============================================================================
# D:\DeiT_Pruning_Project\scripts\run_vivado_dse.tcl
# 與 scripts/run_dse.py 參數 100% 對齊之 Vivado Out-of-Context 自動化合成腳本
# ==============================================================================
catch {close_design}
catch {close_project}

set rtl_dir    "D:/DeiT_Pruning_Project/rtl"
set xdc_file   "D:/Vivado_Projects/deit_pruning_dse/deit_pruning_dse.srcs/constrs_1/new/timing.xdc"
set out_dir    "D:/DeiT_Pruning_Project/proposal/vivado_reports"
set csv_path   "D:/DeiT_Pruning_Project/proposal/vivado_ppa_results.csv"
set part_name  "xc7a200tfbg676-2"
set top_module "deit_ffn_block_top"

file mkdir $out_dir
set summary_csv [open $csv_path "w"]
puts $summary_csv "config,ffn2_num_pe,fetch_cycles,lut,ff,bram,dsp,wns_ns,fmax_mhz,total_power_w,dynamic_power_w"

set configs {
    {"Baseline (64:64)" "64pe" 64 6}
    {"Plan B (64:32)"   "32pe" 32 12}
    {"Plan C (64:16)"   "16pe" 16 24}
    {"Plan D (64:8)"    "8pe"  8  48}
    {"Plan E (64:4)"    "4pe"  4  96}
    {"Plan F (64:2)"    "2pe"  2  192}
}

set sv_files [lsort [glob -nocomplain "${rtl_dir}/*.sv"]]

foreach cfg $configs {
    set cfg_name  [lindex $cfg 0]
    set tag       [lindex $cfg 1]
    set num_pe    [lindex $cfg 2]
    set fetch_cyc [lindex $cfg 3]

    puts "============================================================"
    puts ">>> Vivado DSE: Synthesizing $cfg_name (FFN2_NUM_PE=$num_pe, FFN2_FETCH_CYC=$fetch_cyc)"
    puts "============================================================"

    create_project -in_memory -part $part_name
    read_verilog -sv $sv_files
    read_xdc $xdc_file

    synth_design -top $top_module \
                 -part $part_name \
                 -mode out_of_context \
                 -generic "FFN2_NUM_PE=$num_pe" \
                 -generic "FFN2_FETCH_CYC=$fetch_cyc"

    report_utilization -file "${out_dir}/util_${tag}.rpt"
    report_timing_summary -file "${out_dir}/timing_${tag}.rpt"
    report_power -file "${out_dir}/power_${tag}.rpt"

    set util_str [report_utilization -return_string]
    set lut 0; set ff 0; set bram 0; set dsp 0
    regexp {\|\s*Slice LUTs\*?\s*\|\s*(\d+)} $util_str -> lut
    regexp {\|\s*Slice Registers\s*\|\s*(\d+)} $util_str -> ff
    regexp {\|\s*Block RAM Tile\s*\|\s*([0-9.]+)} $util_str -> bram
    regexp {\|\s*DSPs\s*\|\s*(\d+)} $util_str -> dsp

    set timing_paths [get_timing_paths -max_paths 1 -nworst 1 -setup]
    set wns [get_property SLACK $timing_paths]
    set fmax [format "%.2f" [expr {1000.0 / (10.0 - $wns)}]]

    set pwr_str [report_power -return_string]
    set tot_pwr 0; set dyn_pwr 0
    regexp {\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)} $pwr_str -> tot_pwr
    regexp {\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)} $pwr_str -> dyn_pwr

    puts $summary_csv "$cfg_name,$num_pe,$fetch_cyc,$lut,$ff,$bram,$dsp,$wns,$fmax,$tot_pwr,$dyn_pwr"
    flush $summary_csv

    close_design
    close_project
}

close $summary_csv
puts ">>> ALL 6 DSE RUNS FINISHED! Saved to: $csv_path"