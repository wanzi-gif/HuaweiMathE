"""从 Q3 投票及原始特征表复算当前全量运行，并做源域文件留一检索评估。"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from q5_entropy_case_analysis import DATA, FEATURES, FEATURE_LABELS


def evaluate(out):
    def read(name):
        return json.loads((out / name).read_text(encoding='utf8'))

    settings = read('settings.json')
    votes = pd.read_csv(DATA / 'q3_group_predictions.csv').set_index('group')
    meta = pd.read_csv(DATA / 'source_features_meta.csv')
    src = pd.read_csv(DATA / 'source_features_legacy.csv')[list(FEATURES)].groupby(meta.source_path).median()
    labels = meta.groupby('source_path').label.first().loc[src.index].to_numpy()
    matrix = src.to_numpy()
    targets = pd.read_csv(DATA / 'target_features_legacy.csv').groupby('group')[list(FEATURES)].median()
    def distances(x, pool):
        iqr = np.percentile(pool, 75, axis=0) - np.percentile(pool, 25, axis=0)
        keep = iqr > 1e-8 * np.maximum(1, np.abs(np.median(pool, axis=0)))
        return np.sqrt(np.mean(((pool[:, keep] - x[keep]) / iqr[keep])**2, axis=1)), iqr, keep

    passed, total, errors = Counter(), Counter(), []
    def check(metric, condition, file):
        total[metric] += 1
        passed[metric] += int(condition)
        if not condition:
            errors.append(f'{file} {metric}')

    rows = read('evidence.json')
    check('文件清单', Counter(r['file'] for r in rows) == Counter(votes.index.tolist()), 'A–P')
    for r in rows:
        file = r['file']
        q = votes.loc[file]
        counts = {c: int(q['votes_' + c]) for c in ('B','IR','N','OR')}
        probs = [v/q.n_segments for v in counts.values() if v]
        entropy = -sum(p*math.log2(p) for p in probs)/2
        pair = sorted(counts, key=lambda c: (-counts[c], c != q.predicted_label, c))[:2]
        check('熵、初判、候选及高熵标记', math.isclose(entropy,r['entropy_normalized'],abs_tol=1e-12) and
              pair == r['candidates'] and counts == r['counts'] and r['initial']==q.predicted_label and
              r['selected']==(entropy>=settings['threshold']), file)
        x = targets.loc[file].to_numpy()
        dist, iqr, keep = distances(x, matrix)
        trace = read(f'tool_calls_{file}.json')
        groups, ids = [], {}
        for i,label in enumerate(pair):
            idx = np.flatnonzero(labels==label)
            idx = idx[np.argsort(dist[idx],kind='stable')[:settings['top_k']]]
            groups.append(idx)
            ids[label] = [f'S{j+1:03d}' for j in idx]
            call = trace[i]
            check('分类检索调用', call['tool']=='retrieve_similar_cases' and call['input']=={'category':label,'k':settings['top_k']} and call['output']==r['evidence']['neighbors'][label], file)
            got = call['output']
            for k,j in enumerate(idx):
                check('案例排名、来源及距离', len(got)==len(idx) and got[k]['case']==ids[label][k] and got[k]['source_path']==src.index[j] and np.isclose(got[k]['distance'],dist[j]), file)
        facts = r['evidence']['facts']
        check('比较工具输入输出', len(trace)==3 and trace[2]['tool']=='compare_case_features' and trace[2]['input']=={'case_ids':ids} and trace[2]['output']==facts, file)
        report = (out/r['report']).read_text(encoding='utf8')
        refs = []
        for j,metric in enumerate(FEATURES):
            gaps = [np.median(abs(matrix[idx,j]-x[j])) for idx in groups]
            delta = (gaps[1]-gaps[0])/iqr[j] if keep[j] else 0
            cat = pair[0] if delta>settings['tie_gap'] else pair[1] if delta < -settings['tie_gap'] else 'ambiguous'
            eid = f'E{j+1:02d}'
            f = facts[j]
            check('逐指标数值与倾向', f['metric']==metric and f['id']==eid and np.isclose(x[j],f['target']) and np.allclose(gaps,[f['median_abs_gap'][c] for c in pair]) and f['category']==cat, file)
            section = r['analysis'][cat]
            if eid in section['ids']:
                refs.append(eid)
                parts = [f'{eid} **{FEATURE_LABELS[metric]}**。目标为 {x[j]:.4f}']
                for label,idx in zip(pair,groups):
                    rep = idx[np.argmin(abs(matrix[idx,j]-x[j]))]
                    parts.append(f'{label} 案例 S{rep+1:03d} 为 {matrix[rep,j]:.4f}')
                line = next((line for line in report.splitlines() if line.startswith('- '+eid+' ')), '')
                check('引用的案例及排版数值', all(part in line for part in parts), file)
        check('报告引用覆盖及归属', Counter(refs)==Counter(re.findall(r'^- (E\d+) ',report,re.M))==Counter(e for sec in r['analysis'].values() for e in sec['ids']),file)

    # Unrestricted retrieval: using a candidate-label filter here would make label agreement trivial.
    hits, baseline = [], []
    precision3, hit3, random_hit3 = [], [], []
    ranking_rows = []
    discounts = 1 / np.log2([2, 3, 4])
    for i,x in enumerate(matrix):
        mask = np.arange(len(labels))!=i
        dist, _, _ = distances(x,matrix[mask]); other = labels[mask]
        relevant = other == labels[i]
        top = relevant[np.argsort(dist, kind='stable')[:3]]
        ranks = np.flatnonzero(top) + 1
        first = int(ranks[0]) if ranks.size else 0
        n, positives = len(other), int(relevant.sum())
        ideal = discounts[:min(3, positives)].sum()
        # Random ranking without replacement: first hit at r means r-1 misses followed by a hit.
        miss_prob, expected_rr = 1.0, 0.0
        for rank in (1, 2, 3):
            remaining = n - rank + 1
            expected_rr += miss_prob * positives / remaining / rank
            miss_prob *= max(0, remaining - positives) / remaining
        ranking_rows.append({'query': src.index[i], 'label': labels[i], 'first_hit_rank_at_3': first,
                             'rr3': 1/first if first else 0, 'random_rr3': expected_rr,
                             'ndcg3': float(top @ discounts / ideal) if ideal else 0,
                             'random_ndcg3': positives/n * discounts.sum()/ideal if ideal else 0})
        hits.append(top[0])
        baseline.append(relevant.mean())
        precision3.append(top.mean())
        hit3.append(top.any())
        random_hit3.append(1 - math.comb(int((~relevant).sum()), 3) / math.comb(len(other), 3))
    text = ['# 第五问全目标域评测','', '| 核查项 | 通过 / 总数 |','|---|---:|']
    text += [f'| {k} | {passed[k]}/{n} |' for k,n in total.items()]
    text += ['', '## 源域检索对照','',f'以 {len(labels)} 个有标签源文件逐个留出。每次仅用其余文件估计 IQR，在全部剩余类别中检索最近邻。最近邻同类 {sum(hits)}/{len(hits)}（{np.mean(hits):.1%}），均匀随机选一个剩余文件的同类期望为 {np.mean(baseline):.1%}。同轴承或相关工况可能共享特征，该结果仅衡量当前源域文件库。','', '## 报告来源','',str(dict(Counter(r['analysis_source'] for r in rows))), '', '目标域缺少独立真值。自动核查覆盖计算、调用和引用，Qwen 的语言解读需在真实生成后另行评阅。']
    text += ['', '## Top-3 案例检索质量', '',
             '文件级留一，暂时移除候选类过滤，将故障类别相同定义为相关。每个查询等权。随机基线为从剩余文件中均匀无放回抽取三例的理论期望。', '',
             '| 指标 | IQR 距离排序 | 随机基线 |', '|---|---:|---:|',
             f'| Precision@3 | {np.mean(precision3):.2%} | {np.mean(baseline):.2%} |',
             f'| Hit@3 | {np.mean(hit3):.2%}（{sum(hit3)}/{len(hit3)}） | {np.mean(random_hit3):.2%} |']
    ranking = pd.DataFrame(ranking_rows)
    ranking.to_csv(out/'retrieval_ranking_detail.csv', index=False, encoding='utf-8-sig')
    text += [f'| MRR@3 | {ranking.rr3.mean():.4f} | {ranking.random_rr3.mean():.4f} |',
             f'| nDCG@3 | {ranking.ndcg3.mean():.4f} | {ranking.random_ndcg3.mean():.4f} |', '',
             'MRR 对首次同类命中按名次取倒数，前三名均未命中记零。nDCG 使用二元同类标签和对数位置折扣。']
    if errors: text += ['', '失败项', *errors]
    (out/'evaluation.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print('\n'.join(text)); return bool(errors)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DATA/'q5_entropy'/'offline')
    raise SystemExit(evaluate(parser.parse_args().output))
