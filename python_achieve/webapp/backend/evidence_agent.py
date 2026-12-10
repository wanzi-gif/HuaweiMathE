"""记录级证据查询：纯本地规则，不调用 LLM。

在线对话由 webapp/backend/react_agent.py 的 LangChain tool-calling 负责；
本模块只在 use_llm=False 或模型调用失败时给出确定性的关键词查询结果。
"""
import re


def local_answer(row, question, history=None):
    record = row['file']
    evidence = row['evidence']
    prefix = f'{record}/'

    def votes():
        return {prefix + 'votes': (
            f"初判 {row['initial']}。{row['total']} 个窗口的得票为 {row['counts']}。"
            f"归一化熵 {row['entropy_normalized']:.4f}，"
            f"{'已' if row['selected'] else '未'}标记高熵复核。")}

    def neighbors():
        return {prefix + c['case']: (
            f"{label} 类案例 {c['case']}，距离 {c['distance']:.4f}，"
            f"来源 {c['source_path']}。")
            for label, group in evidence['neighbors'].items() for c in group}

    def compare():
        cards = {}
        for f in evidence['facts']:
            direction = ('难以区分' if f['category'] == 'ambiguous'
                         else '更接近 ' + f['category'] + ' 类案例')
            refs = '，'.join(
                f"{label} 组中位绝对差 {gap:.4g}"
                f"（代表案例 {f['representative'][label]['case']}）"
                for label, gap in f['median_abs_gap'].items())
            cards[prefix + f['id']] = (
                f"{f['metric']} 目标值 {f['target']:.4g}，{refs}，按当前阈值{direction}。")
        return cards

    def shap():
        values = '、'.join(
            f"{r['name']} {r['mean_abs_shap']:.4g}" for r in evidence.get('shap', []))
        return {prefix + 'SHAP': (values + '。平均绝对贡献仅表示重要程度。')
                if values else '当前记录缺少 SHAP 数据。'}

    tools = {'votes': votes, 'neighbors': neighbors,
             'compare': compare, 'shap': shap}
    available, trace = {}, []

    def lookup(name):
        cards = tools[name]()
        available.update(cards)
        trace.append({'tool': name, 'record': record, 'references': list(cards)})
        return cards

    if 'shap' in question.lower():
        ids = list(lookup('shap'))
    elif any(w in question for w in ('难以', '混淆', '特征', '指标', '支持', '区分')):
        lookup('compare')
        ambiguous = any(w in question for w in ('难以', '混淆', '区分'))
        label = re.search(r'\b(B|N|IR|OR)\b', question.upper())
        facts = [f for f in evidence['facts']
                 if (f['category'] == 'ambiguous' if ambiguous
                     else f['category'] == label[1] if label
                     else f['category'] != 'ambiguous')]
        ids = [prefix + f['id'] for f in facts[:5]]
    elif any(w in question for w in ('案例', '相似')) or re.search(r'S\d{3}', question.upper()):
        ids = list(lookup('neighbors'))
        case = re.search(r'S\d{3}', question.upper())
        if case:
            ids = [i for i in ids if i == prefix + case[0]]
    elif any(w in question for w in ('熵', '得票', '预测', '复核', '初判', '窗口', '报告')):
        ids = list(lookup('votes'))
    else:
        ids = []

    ids = list(dict.fromkeys(ids))
    answer = ('\n'.join(f'[{i}] {available[i]}' for i in ids)
              or '当前证据不足以回答这个问题。可查询得票、相似案例、特征对比或 SHAP。')
    return {'answer': answer, 'citations': ids, 'mode': 'local', 'model': '',
            'tool_calls': trace, 'notice': ''}
