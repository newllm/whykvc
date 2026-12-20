"""AI 集群规划 · 教学仿真
PUE 假设为 1.25，共享网络与存储固定 20 kW，每台八卡服务器另有 1 kW 主机开销。整机上限 = 向下取整((设施 kW ÷ 1.25 − 20) ÷ (1 + 8 × 单卡 W/1000))。
这是功率约束下的上限。再用交换机端口、上行带宽、存储读速和机柜功率分别限额，取最小值。实际规划还需要设施团队验证冗余、散热和峰值余量。
"""

import math


def estimate(facility_kw, card_w):
    it_kw = facility_kw / 1.25 - 20
    server_kw = 1 + 8 * card_w / 1000
    return math.floor(it_kw / server_kw)


if __name__ == "__main__":
    print("设施 kW | 单卡 W | 可部署整机数")
    for facility_kw in (100, 200, 400):
        for card_w in (300, 500, 700):
            result = estimate(facility_kw, card_w)
            assert math.isfinite(result) and result >= 0
            print(f"{facility_kw} | {card_w} | {result:.6g}")
