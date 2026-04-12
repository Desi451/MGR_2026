import json
from collections import Counter

# Bardziej zaawansowana analiza 3 datasetow RAG

files = {
    'opieka_rag': 'requirement_pipeline/datasets/jsonl_with_context/dataset_opieka_rag.jsonl',
    'rynek_rag': 'requirement_pipeline/datasets/jsonl_with_context/dataset_rynek_rag.jsonl',
    'uokik_rag': 'requirement_pipeline/datasets/jsonl_with_context/dataset_uokik_rag.jsonl',
}

for ds_name, path in files.items():
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    print(f"\n{'='*60}")
    print(f"  {ds_name} ({len(data)} probek)")
    print(f"{'='*60}")
    
    # 1. Duplikaty kontekstow
    context_counter = Counter()
    for item in data:
        user_c = item['messages'][0]['content']
        if 'Kontekst:' in user_c and 'Pytanie:' in user_c:
            ctx = user_c.split('Pytanie:')[0].strip()
            context_counter[ctx] += 1
    
    dup_contexts = {k: v for k, v in context_counter.items() if v > 1}
    print(f"\n  Unikalne konteksty: {len(context_counter)}, z powtorzeniami (>1): {len(dup_contexts)}")
    top3 = sorted(dup_contexts.items(), key=lambda x: -x[1])[:3]
    for ctx, cnt in top3:
        print(f"    {cnt}x: {ctx[:100]}...")
    
    # 2. Rozklad dlugosci odpowiedzi
    lens = []
    for item in data:
        for m in item['messages']:
            if m['role'] == 'assistant':
                lens.append(len(m['content'].split()))
    
    print(f"\n  Rozklad dlugosci odpowiedzi:")
    buckets = [(0,30), (30,50), (50,70), (70,90), (90,200)]
    for lo, hi in buckets:
        cnt = sum(1 for l in lens if lo <= l < hi)
        print(f"    {lo}-{hi} slow: {cnt} ({cnt/len(lens)*100:.1f}%)")
    
    # 3. Formulaicznosc - top poczatki odpowiedzi
    start_phrases = Counter()
    for item in data:
        for m in item['messages']:
            if m['role'] == 'assistant':
                words = m['content'].split()[:4]
                phrase = ' '.join(words)
                start_phrases[phrase] += 1
    
    print(f"\n  Najczestsze poczatki odpowiedzi:")
    for phrase, cnt in start_phrases.most_common(10):
        pct = cnt / len(data) * 100
        print(f"    {cnt}x ({pct:.1f}%): \"{phrase}...\"")
    
    # 4. Sprawdz calkowite duplikaty odpowiedzi
    answer_counter = Counter()
    for item in data:
        for m in item['messages']:
            if m['role'] == 'assistant':
                answer_counter[m['content'].strip()] += 1
    
    dup_answers = {k: v for k, v in answer_counter.items() if v > 1}
    print(f"\n  Calkowite duplikaty odpowiedzi: {len(dup_answers)} unikalnych tekstow powtorzonych")
    top_dup_a = sorted(dup_answers.items(), key=lambda x: -x[1])[:3]
    for ans, cnt in top_dup_a:
        print(f"    {cnt}x: \"{ans[:80]}...\"")
    
    # 5. Context-Question mismatch (pytanie nie pasuje do kontekstu)
    mismatch = 0
    for item in data:
        user_c = item['messages'][0]['content']
        if 'Kontekst:' in user_c and 'Pytanie:' in user_c:
            ctx = user_c.split('Pytanie:')[0].replace('Kontekst:', '', 1).strip().lower()
            question = user_c.split('Pytanie:')[-1].strip().lower()
            # Kluczowe slowa z pytania (4+ znakow)
            q_keywords = set(w.strip('?.,!') for w in question.split() if len(w) > 4)
            ctx_text = ctx.lower()
            # Ile slow kluczowych z pytania wystepuje w kontekscie
            found = sum(1 for w in q_keywords if w in ctx_text)
            ratio = found / len(q_keywords) if q_keywords else 1
            if ratio < 0.2:  # mniej niz 20% slow kluczowych z pytania w kontekscie
                mismatch += 1
    
    print(f"\n  Context-Question mismatch (<20% overlap): {mismatch}/{len(data)} ({mismatch/len(data)*100:.1f}%)")
