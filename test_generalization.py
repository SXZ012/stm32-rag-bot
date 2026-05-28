"""泛化能力测试——找系统短板的测试集"""
import os, sys, time

os.environ["HF_HUB_OFFLINE"] = "1"
api_key = os.environ.get("API_KEY", "")
if not api_key:
    print("请设置 API_KEY 环境变量")
    sys.exit(1)

from rag_engine import RAGEngine

TESTS = {
    # ===== 1. 冷门外设（无手工规则，考验泛化检索能力）=====
    "冷门-SDIO": "SDIO接口的时钟频率最大是多少，挂载在哪个总线",
    "冷门-DAC": "DAC输出缓冲器使能后能驱动多大的负载，输出电压范围如何计算",
    "冷门-CRC": "CRC计算单元支持的CRC多项式有哪些，输入数据格式是什么",
    "冷门-RNG": "随机数生成器RNG的时钟源和熵源分别是什么",
    "冷门-DCMI": "DCMI摄像头接口支持的最大像素时钟频率是多少",
    "冷门-FSMC": "FSMC的NOR闪存控制器支持哪些访问模式，时序参数怎么设置",
    "冷门-SAI": "SAI音频接口支持哪些音频协议和数据格式",
    "冷门-CAN": "CAN控制器的过滤器组有多少个，标识符掩码模式怎么配置",

    # ===== 2. 表格密集型问题（考验模型解析表格能力）=====
    "表格-DMA映射": "USART3_RX接收请求映射到DMA1的哪个stream和channel",
    "表格-中断向量": "EXTI0和EXTI1中断的中断向量号分别是多少，在中断向量表中的位置",
    "表格-GPIO复用": "PA2可以复用为哪些功能，AF1-AF7分别是什么外设",
    "表格-时钟源": "RCC_DCKCFGR寄存器的TIMPRE位配置后，APB1和APB2定时器时钟分别怎么变化",

    # ===== 3. 复合问题（考验多步骤推理能力）=====
    "复合-TIM+DAC": "如何用TIM6触发DAC转换，同时用DMA搬运数据到DAC_DHR寄存器",
    "复合-EXTI+NVIC": "配置PA0作为外部中断输入检测按键按下，从GPIO配置到NVIC使能的完整步骤",
    "复合-USB+时钟": "USB OTG FS需要48MHz时钟，从HSE 25MHz晶振经过PLL得到48MHz的完整配置步骤",
    "复合-多时钟域": "一个外设使用APB1时钟、另一个使用APB2时钟，两者通过同一个DMA控制器的不同stream搬运数据时有什么限制",

    # ===== 4. 跨章节关联（考验信息整合能力）=====
    "跨章-TIM1+GPIO": "配置TIM1_CH1输出PWM到PA8，列出需要配置的寄存器清单",
    "跨章-USART+DMA": "使用DMA从USART2连续接收不定长数据，如何配置IDLE中断检测帧结束",
    "跨章-SPI+DMA": "SPI1使用DMA2发送大量数据时，DMA传输完成中断和SPI的TXE中断在触发时序上有什么区别",
    "跨章-ADC+注入组": "ADC1的注入通道组有4个通道，触发方式为定时器触发，怎么配置注入序列和触发源",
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

        issues = []
        if not answer or answer.strip() == "":
            issues.append("空回答")
        refused = "根据现有资料无法回答" in answer[:100] or "根据现有参考资料无法" in answer[:100]
        if refused and len(answer) < 80:
            issues.append("过于简短地拒绝")
        if len(answer) > 1200:
            issues.append(f"回答过长({len(answer)}字)")
        if "错误" in answer[:30] or "出错" in answer[:30]:
            issues.append("回答中含错误提示")
        if len(pages) == 0:
            issues.append("无来源页")

        status = "⚠️ " + ", ".join(issues) if issues else "✅"
        refused_flag = "🟡(拒绝)" if refused and status == "✅" else ""
        print(f"{status}{refused_flag} | 来源页: {pages}")
        print(f"回答: {answer[:350]}")

        results[qid] = {
            "status": status,
            "answer": answer[:350],
            "pages": pages,
            "refused": refused,
        }
    except Exception as e:
        print(f"❌ 异常: {e}")
        results[qid] = {"status": f"❌ {e}", "answer": "", "pages": [], "refused": False}

print("\n\n" + "="*60)
print("泛化能力测试汇总")
print("="*60)
pass_count = sum(1 for r in results.values() if r["status"].startswith("✅"))
fail_count = len(results) - pass_count
refused_count = sum(1 for r in results.values() if r["refused"])
print(f"通过: {pass_count}/{len(results)}  异常: {fail_count}  诚实拒绝: {refused_count}")
print()
for qid, r in results.items():
    if not r["status"].startswith("✅"):
        print(f"  ❌ {qid}: {r['status']}")
    elif r["refused"]:
        print(f"  🟡 {qid}: 诚实拒绝（检索不到相关内容）")
print()
unknown = [qid for qid, r in results.items() if r["refused"]]
print(f"冷门外设拒绝率: {len([u for u in unknown if '冷门' in u])}/{len([t for t in TESTS if '冷门' in t])}")
print(f"表格密集拒绝率: {len([u for u in unknown if '表格' in u])}/{len([t for t in TESTS if '表格' in t])}")
print(f"复合问题拒绝率: {len([u for u in unknown if '复合' in u])}/{len([t for t in TESTS if '复合' in t])}")
print(f"跨章关联拒绝率: {len([u for u in unknown if '跨章' in u])}/{len([t for t in TESTS if '跨章' in t])}")
