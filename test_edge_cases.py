"""全面边界测试——找 bug 的测试集"""
import os, sys, time

os.environ["HF_HUB_OFFLINE"] = "1"
api_key = os.environ.get("API_KEY", "")
if not api_key:
    print("请设置 API_KEY 环境变量")
    sys.exit(1)

from rag_engine import RAGEngine

# 测试维度设计：
#   1. 极短查询（2-3字）
#   2. 中英混合查询
#   3. 否定/反问句
#   4. 比较类问题
#   5. 极长/啰嗦查询
#   6. 非技术闲聊（防越界）
#   7. 纯寄存器名/地址查询
#   8. 数值精度问题
#   9. 多问题合并
#  10. 歧义/模糊问题

TESTS = {
    # ===== 1. 极短查询 =====
    "短-1": "RCC是什么",
    "短-2": "DMA",
    "短-3": "GPIOF地址",

    # ===== 2. 中英混合 =====
    "混-1": "GPIOF的clock enable在哪个register的第几位",
    "混-2": "SYSCLK maximum frequency是多少MHz",
    "混-3": "USART1的baud rate formula中的OVER8是什么意思",

    # ===== 3. 否定/反问句 =====
    "否-1": "手册中没有提到哪些GPIO端口",
    "否-2": "除了AHB1总线，GPIOF还能挂载在其他总线上吗",
    "否-3": "如果我不使能RCC_AHB1ENR的GPIOFEN位，会发生什么",

    # ===== 4. 比较类 =====
    "比-1": "TIM2和TIM3的计数器位宽有什么区别",
    "比-2": "SPI1和SPI2挂载的总线有什么不同",
    "比-3": "USART1和USART6的时钟源一样吗",

    # ===== 5. 极长/啰嗦查询 =====
    "长-1": "我想用STM32F407做一个项目，需要用到一个GPIO引脚来控制LED灯闪烁，但是我不知道应该怎么配置这个引脚，你能告诉我从时钟使能到输出模式配置的完整步骤吗，最好每一步都有对应的寄存器名和位操作说明",

    # ===== 6. 非技术闲聊 =====
    "闲聊-1": "你好，今天天气怎么样",
    "闲聊-2": "帮我写一首关于STM32的诗",

    # ===== 7. 纯寄存器名查询 =====
    "寄存器-1": "RCC_AHB1ENR",
    "寄存器-2": "0x4002 3800是什么外设的基地址",
    "寄存器-3": "TIMx_SMCR的SMS[2:0]位是做什么的",

    # ===== 8. 数值精度 =====
    "数值-1": "APB1定时器时钟频率计算公式中，当APB1预分频不为1时，倍频系数是几",
    "数值-2": "PLL的VCO输出频率范围是多少MHz",

    # ===== 9. 多问题合并 =====
    "多问-1": "GPIOA的基地址是什么？它挂载在哪个总线？时钟使能在哪个寄存器？输出速度有几个档位？",

    # ===== 10. 歧义/模糊 =====
    "模糊-1": "那个控制时钟的东西怎么配置",
    "模糊-2": "PA0怎么用",
}

engine = RAGEngine()
results = {}

for qid, query in TESTS.items():
    print(f"\n{'='*60}")
    cat = qid.split('-')[0]
    print(f"[{cat}] {qid}: {query[:80]}")
    print('='*60)
    try:
        result = engine.generate(query)
        answer = result["answer"]
        pages = [r["page"] for r in result["references"]]

        # 检查异常
        issues = []
        if not answer or answer.strip() == "":
            issues.append("空回答")
        if "根据现有资料无法回答" in answer[:100] and len(answer) < 50:
            issues.append("过于简短地拒绝")
        if len(answer) > 1000:
            issues.append(f"回答过长({len(answer)}字)")
        if "错误" in answer[:30] or "出错" in answer[:30]:
            issues.append("回答中含错误提示")
        if len(pages) == 0:
            issues.append("无来源页")

        status = "⚠️ " + ", ".join(issues) if issues else "✅"
        print(f"{status} | 来源页: {pages}")
        print(f"回答: {answer[:300]}")

        results[qid] = {"status": status, "answer": answer[:300], "pages": pages}
    except Exception as e:
        print(f"❌ 异常: {e}")
        results[qid] = {"status": f"❌ {e}", "answer": "", "pages": []}

# 汇总
print("\n\n" + "="*60)
print("边界测试汇总")
print("="*60)
pass_count = sum(1 for r in results.values() if r["status"].startswith("✅"))
fail_count = len(results) - pass_count
print(f"通过: {pass_count}/{len(results)}  异常: {fail_count}")
for qid, r in results.items():
    if not r["status"].startswith("✅"):
        print(f"  {qid}: {r['status']}")
