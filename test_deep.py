"""第二轮深度测试——更刁钻的角度"""
import os, sys, time

os.environ["HF_HUB_OFFLINE"] = "1"
api_key = os.environ.get("API_KEY", "")
if not api_key:
    print("请设置 API_KEY 环境变量")
    sys.exit(1)

from rag_engine import RAGEngine

TESTS = {
    # ===== 1. DMA通道映射 =====
    "DMA-1": "USART2_TX用的是DMA1的哪个stream和哪个channel",
    "DMA-2": "ADC1的DMA请求映射到DMA2的哪个stream和channel",

    # ===== 2. NVIC中断 =====
    "NVIC-1": "USART1全局中断的中断向量号是多少",
    "NVIC-2": "STM32F407支持多少级中断优先级，优先级分组怎么配置",

    # ===== 3. 看门狗 =====
    "WDG-1": "独立看门狗IWDG的预分频器和重装载寄存器分别叫什么",
    "WDG-2": "窗口看门狗的上窗口和下窗口是什么意思",

    # ===== 4. 定时器高级功能 =====
    "TIM-1": "TIM1的刹车输入BRK和刹车2输入BRK2有什么区别",
    "TIM-2": "PWM中心对齐模式中，CMS位配置为多少",

    # ===== 5. RTC/备份域 =====
    "RTC-1": "备份域包括哪些外设，备份SRAM有多少字节",
    "RTC-2": "RTC唤醒定时器的时钟源可以是哪些",

    # ===== 6. 电源管理 =====
    "PWR-1": "PVD可编程电压检测可以设置哪些电压阈值",
    "PWR-2": "进入待机模式后哪些寄存器会丢失数据",

    # ===== 7. 调试接口 =====
    "DBG-1": "SWD接口需要几个引脚，分别是哪几个",
    "DBG-2": "DBGMCU在低功耗调试中有什么作用",

    # ===== 8. 系统架构 =====
    "SYS-1": "STM32F407有几个AHB总线矩阵，总线主设备有哪些",
    "SYS-2": "CCM SRAM的大小是多少，有什么特殊用途",

    # ===== 9. 寄存器位域 =====
    "BIT-1": "USART_SR寄存器的TC位和TXE位有什么区别，什么时候置位",
    "BIT-2": "GPIOx_IDR和GPIOx_ODR的复位值是多少",

    # ===== 10. 极限/陷阱问题 =====
    "陷阱-1": "STM32F407有几个CAN接口，CAN1的基地址是什么",
    "陷阱-2": "USB OTG FS和USB OTG HS的时钟分别从哪里来",
    "陷阱-3": "以太网MAC的MII和RMII接口有什么区别，各需要多少引脚",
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

print("\n\n" + "="*60)
print("第二轮深度测试汇总")
print("="*60)
pass_count = sum(1 for r in results.values() if r["status"].startswith("✅"))
fail_count = len(results) - pass_count
print(f"通过: {pass_count}/{len(results)}  异常: {fail_count}")
for qid, r in results.items():
    if not r["status"].startswith("✅"):
        print(f"  {qid}: {r['status']}")
