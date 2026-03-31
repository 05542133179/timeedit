import json, glob, os

base = 'results/sweep_lora_20260330_211643'
out_file = '/mnt/data/lixudong/code/KE/timeedit/chronoexpert_project/shiyan.md'

with open(out_file, 'w') as f:
    f.write('# ChronoExpert 参数搜索实验记录\n\n')
    f.write('> **自动生成的逐轮参数扫描报表 (Phase 1)**\n\n')
    
    rounds = ['round1', 'round2', 'round3', 'round4']
    for rnd in rounds:
        exp_dirs = sorted(glob.glob(f'{base}/{rnd}_*'))
        if not exp_dirs:
            continue
            
        f.write(f'## {rnd.capitalize()}\n')
        f.write('| 实验名称 | 总体准确率 | Current | Before | After | Simple Entity | Simple Time |\n')
        f.write('|------------|-------------|---------|--------|-------|---------------|-------------|\n')
        
        for exp_dir in exp_dirs:
            name = os.path.basename(exp_dir)
            files = sorted(glob.glob(f'{exp_dir}/**/summary.json', recursive=True))
            if not files:
                f.write(f'| {name} | 进行中... | - | - | - | - | - |\n')
                continue
                
            total_c, total_t = 0, 0
            qtypes = {}
            for file in files:
                try:
                    d = json.load(open(file))
                    for k,v in d.get('results',{}).items():
                        qtypes.setdefault(k, {'c':0,'t':0})
                        qtypes[k]['c'] += v.get('correct',0)
                        qtypes[k]['t'] += v.get('total',0)
                        total_c += v.get('correct',0)
                        total_t += v.get('total',0)
                except:
                    continue
                    
            if total_t == 0:
                f.write(f'| {name} | 解析失败 | - | - | - | - | - |\n')
                continue
                
            acc = total_c/total_t*100
            
            def get_acc(qt):
                if qt in qtypes and qtypes[qt]['t'] > 0:
                    return f"{qtypes[qt]['c']/qtypes[qt]['t']*100:.1f}%"
                return "-"
                
            f.write(f'| {name} | **{acc:.1f}%** | {get_acc("current")} | {get_acc("before")} | {get_acc("after")} | {get_acc("simple_entity")} | {get_acc("simple_time")} |\n')
            
        f.write('\n')

with open(f'{base}/aggregated_results.md', 'w') as f:
    f.write(open(out_file).read())

print(f'Final Phase 1 Data written to {out_file}')
