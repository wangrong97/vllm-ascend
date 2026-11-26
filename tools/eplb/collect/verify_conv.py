"""PD proxy 对话正确性验证:已知答案的算术题,跨多个迁移 cycle 反复问答。
用法: python3 verify_conv.py [rounds]"""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
# (题面, 答案必须包含的子串)
CASES = [
    ("计算 23 * 47 等于多少,只回答算式与结果", "1081"),
    ("计算 128 + 256 等于多少,只回答结果", "384"),
    ("计算 15 * 15 等于多少,只回答结果", "225"),
    ("计算 1024 - 512 等于多少,只回答结果", "512"),
    ("计算 7 * 8 等于多少,只回答结果", "56"),
    ("计算 99 * 3 等于多少,只回答结果", "297"),
    ("计算 45 + 55 等于多少,只回答结果", "100"),
    ("计算 2 的 10 次方等于多少,只回答结果", "1024"),
]

def ask(prompt):
    body = json.dumps({
        "model": "dsv",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256, "temperature": 0,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]

rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
total = ok = 0
for rd in range(rounds):
    for prompt, needle in CASES:
        total += 1
        try:
            answer = ask(prompt)
            hit = needle in answer
        except Exception as e:
            answer, hit = f"ERR {e}", False
        ok += hit
        if not hit:
            print(f"[r{rd}] FAIL q='{prompt[:24]}' want~{needle} got='{answer[:80]}'")
    print(f"round {rd}: cumulative {ok}/{total} correct  ({time.strftime('%H:%M:%S')})")
print(f"FINAL: {ok}/{total} correct")
sys.exit(0 if ok == total else 1)
