# ACC 遥测 + 控制算法自动驾驶优化方案

> 适用场景：Assetto Corsa Competizione（ACC）中基于遥测数据与脚本控制实现自动驾驶。  
> 当前问题：先由人工跑一圈飞驰圈，再让脚本分析和控制车辆，但路线没有优化，油门、刹车、方向控制不够平滑。

---

## 1. 问题诊断

当前系统的问题本质上不是“遥测数据不够”，而是控制逻辑很可能还停留在：

```text
人工快圈输入 / 轨迹  →  脚本分析  →  模仿或局部修正
```

这会导致几个典型问题：

1. **路线不优**  
   人工飞驰圈本身可能有修正、失误、方向抖动或刹车点偏差。脚本如果直接模仿人工轨迹，就会继承这些问题。

2. **方向控制不平滑**  
   如果方向盘输入来自人工数据或简单误差修正，很容易出现左右抽动，尤其在高速弯和直道末端。

3. **油门刹车不稳定**  
   如果逻辑是“速度高了就刹，速度低了就给油”，会出现油门和刹车频繁切换。

4. **缺少路线优化**  
   人工圈只能作为初始参考线，不能等同于最优 racing line。

推荐将系统从“模仿人工操作”改成：

```text
遥测采集
  ↓
赛道 / 路线表示：R(s) = x(s), y(s), ψ(s), κ(s)
  ↓
速度规划：v_ref(s)
  ↓
控制器：方向控制 + 油门刹车控制 + 输入平滑
  ↓
ACC 输入
```

其中 `s` 是沿赛道的弧长坐标。控制器应该根据车辆当前在赛道上的位置 `s` 来决定目标路线和目标速度，而不是根据“第几毫秒该打多少方向、踩多少油门”。

---

## 2. 总体架构

```mermaid
flowchart TD
    A[ACC 遥测数据] --> B[数据清洗与重采样]
    B --> C[生成空间轨迹 R(s)]
    C --> D[曲率 κ(s) 与航向 ψ(s)]
    D --> E[速度规划 v_ref(s)]
    E --> F[横向控制器]
    E --> G[纵向控制器]
    F --> H[方向输入平滑]
    G --> I[油门 / 刹车输入平滑]
    H --> J[发送控制到 ACC]
    I --> J
```

建议把系统拆成四个核心模块：

| 模块 | 作用 |
|---|---|
| 轨迹模块 | 把人工圈转换为平滑空间路线 `R(s)` |
| 速度规划模块 | 为赛道每个位置生成目标速度 `v_ref(s)` |
| 横向控制模块 | 根据当前位置跟踪路线，输出方向盘控制 |
| 纵向控制模块 | 根据目标速度输出油门和刹车 |

---

## 3. 从人工快圈生成空间轨迹

### 3.1 需要采集的数据

建议至少记录：

```text
t, x, y, yaw, speed, steer, throttle, brake, gear, yaw_rate, acc_x, acc_y
```

其中关键数据是：

| 字段 | 用途 |
|---|---|
| `x, y` | 生成赛道轨迹 |
| `yaw` | 计算车头方向和航向误差 |
| `speed` | 生成速度曲线、调参 |
| `steer` | 仅用于分析，不建议直接模仿 |
| `throttle, brake` | 仅用于分析，不建议直接模仿 |
| `acc_x, acc_y` | 估计加速、刹车和横向抓地极限 |

---

### 3.2 数据处理流程

人工圈不要直接按时间回放，而是要转换成基于弧长 `s` 的空间轨迹。

推荐流程：

```text
1. 去掉出界、低速、失控、明显异常的数据点
2. 用 x, y 计算累计距离 s
3. 按 s 等间距重采样，例如每 0.5m 或 1m 一个点
4. 拟合周期样条：x(s), y(s)
5. 计算航向 ψ_ref(s)
6. 计算曲率 κ(s)
```

计算航向：

```text
ψ_ref(s) = atan2(y'(s), x'(s))
```

计算曲率：

```text
κ(s) = (x'(s)y''(s) - y'(s)x''(s)) / (x'(s)^2 + y'(s)^2)^(3/2)
```

最终得到：

```text
R(s) = x(s), y(s), ψ(s), κ(s)
```

这条轨迹才是控制器应该跟踪的目标。

---

## 4. 路线跟踪：横向控制

横向控制的目标是输出方向盘控制，让车辆稳定跟踪目标路线。

建议优先尝试两种方案：

1. **Pure Pursuit**：简单、稳定、容易实现。
2. **Stanley Controller**：更适合高速跟踪，调好后稳定性较好。

---

## 5. Pure Pursuit 控制器

### 5.1 核心思想

Pure Pursuit 的思路是：

```text
当前车辆位置
  ↓
找到轨迹上最近点 s
  ↓
取前方 Ld 米的目标点 s + Ld
  ↓
将目标点转换到车辆坐标系
  ↓
根据目标点横向偏差计算方向盘输入
```

### 5.2 动态前视距离

前视距离 `Ld` 不应固定，建议随速度变化：

```text
Ld = clamp(L0 + kv * speed, Lmin, Lmax)
```

初始参数建议：

```text
Lmin = 4m
Lmax = 25m
L0   = 3m
kv   = 0.25 ~ 0.5
```

调参原则：

| 现象 | 调整方向 |
|---|---|
| 方向左右抽 | 增大 `Ld` |
| 弯心贴不上 | 减小低速 `Ld` |
| 高速弯不稳 | 增大高速 `Ld` |
| 转向反应迟钝 | 减小 `Ld` 或提高控制频率 |

---

## 6. Stanley 控制器

### 6.1 控制公式

Stanley 控制可以写成：

```text
steer_raw = steer_ff + heading_error + atan(k_e * lateral_error / (speed + v0))
```

其中：

```text
steer_ff = atan(wheelbase * κ_ref)
```

含义：

| 项 | 作用 |
|---|---|
| `steer_ff` | 根据路线曲率提前打方向 |
| `heading_error` | 修正车辆朝向误差 |
| `lateral_error` | 修正车辆横向偏离 |
| `k_e` | 横向误差增益 |
| `v0` | 防止低速分母过小 |

初始参数建议：

```text
k_e = 0.3 ~ 1.5
v0  = 5.0
```

### 6.2 常见问题

| 现象 | 常见原因 | 处理 |
|---|---|---|
| 方向来回摆 | `k_e` 太大 | 降低 `k_e` |
| 高速弯不稳 | 路线曲率噪声大，控制太激进 | 平滑曲率，降低增益 |
| 低速转向不足 | `v0` 太大或增益太小 | 降低 `v0` 或提高 `k_e` |
| 过弯时车身横向偏离 | 前馈不足或目标路线不合理 | 检查 `κ_ref` 和 racing line |

---

## 7. 目标速度规划 v_ref(s)

油门和刹车不要模仿人工输入，而应该跟踪一条连续的目标速度曲线：

```text
v_ref(s)
```

也就是赛道每个位置的目标速度。

---

### 7.1 根据曲率估计弯中速度

先根据路线曲率计算理论弯中速度：

```text
v_curve(s) = sqrt(a_lat_max / (abs(κ(s)) + ε))
```

其中：

| 参数 | 含义 |
|---|---|
| `a_lat_max` | 最大可用横向加速度 |
| `κ(s)` | 路线曲率 |
| `ε` | 防止除零的小数 |

`a_lat_max` 可以从人工快圈估计：

```text
a_lat = speed^2 * κ
```

然后取人工快圈中 `abs(a_lat)` 的 90% ~ 95% 分位数作为初始值。

建议初期保守一点，不要直接贴极限。

---

### 7.2 反向刹车传播

从弯心目标速度往前倒推刹车点：

```python
for i in reversed(range(n - 1)):
    v[i] = min(
        v[i],
        sqrt(v[i + 1] ** 2 + 2 * brake_accel_limit * ds)
    )
```

含义：

```text
如果前方某个弯必须降到较低速度，
那么当前位置的速度也不能高到来不及刹车。
```

---

### 7.3 正向加速传播

从弯心往后推加速能力：

```python
for i in range(n - 1):
    v[i + 1] = min(
        v[i + 1],
        sqrt(v[i] ** 2 + 2 * accel_limit * ds)
    )
```

这样生成的速度曲线会自然包含：

```text
直道加速
刹车点
入弯降速
弯中最低速度
出弯加速
```

---

## 8. 纵向控制：油门与刹车

纵向控制不要直接写成：

```text
速度低了 → 给油
速度高了 → 刹车
```

这种方式容易导致油门刹车频繁切换。

推荐使用目标加速度控制：

```text
e_v = v_ref - v_current

a_cmd = a_ref + Kp * e_v + Kd * d(e_v)/dt
```

然后再把 `a_cmd` 映射为油门和刹车：

```text
如果 a_cmd > 正阈值：
    throttle = map_accel_to_throttle(a_cmd)
    brake = 0

如果 a_cmd < 负阈值：
    throttle = 0
    brake = map_decel_to_brake(-a_cmd)

否则：
    throttle = 0
    brake = 0
    coast
```

---

### 8.1 加死区和迟滞

为了避免油门刹车来回跳，一定要加 deadband：

```text
throttle_deadband = +0.2 m/s²
brake_deadband    = -0.3 m/s²
```

否则车辆在目标速度附近会出现：

```text
油门 0.2 → 刹车 0.1 → 油门 0.3 → 刹车 0.1
```

这会严重影响稳定性和圈速。

---

## 9. 输入平滑：Rate Limiter

不要只依赖低通滤波。低通滤波过强会带来延迟，延迟又会导致方向控制更加不稳定。

推荐对方向、油门、刹车都加变化率限制。

```python
def rate_limit(prev, target, max_rate, dt):
    delta = target - prev
    max_delta = max_rate * dt
    delta = max(-max_delta, min(max_delta, delta))
    return prev + delta
```

初始参数建议：

```text
steer_rate_limit    = 1.5 ~ 4.0 / s
throttle_rate_limit = 2.0 ~ 5.0 / s
brake_rate_limit    = 3.0 ~ 8.0 / s
```

方向变化率建议随速度变化：

```text
高速：方向变化率更小
低速：方向变化率可以大一点
```

更重要的是，优先平滑：

```text
路线曲率 κ(s)
目标速度 v_ref(s)
目标加速度 a_ref(s)
```

不要只在最后对 `steer/throttle/brake` 做低通。

---

## 10. 主控制循环伪代码

```python
while running:
    state = read_telemetry()

    # 1. 延迟补偿，估计几十毫秒后的车辆位置
    pred = predict_state(state, latency=0.05)

    # 2. 找到车辆在路线上的投影点
    s = path.project(pred.x, pred.y)

    # 3. 取前方参考点
    Ld = clamp(L0 + kv * pred.speed, Lmin, Lmax)
    ref = path.sample(s + Ld)

    # 4. 计算横向误差与航向误差
    lateral_error = compute_lateral_error(pred, ref)
    heading_error = wrap_angle(ref.yaw - pred.yaw)
    kappa_ref = ref.curvature

    # 5. Stanley / Pure Pursuit 方向控制
    steer_ff = atan(wheelbase * kappa_ref)
    steer_raw = steer_ff + heading_error + atan(k_e * lateral_error / (pred.speed + v0))

    # 6. 归一化为 ACC 控制输入
    steer_target = normalize_steer(steer_raw)

    # 7. 读取速度参考
    v_target = speed_profile.sample(s + speed_preview_time * pred.speed)
    a_ref = speed_profile.accel_at(s)

    # 8. 纵向控制
    e_v = v_target - pred.speed
    a_cmd = a_ref + Kp_v * e_v + Kd_v * (e_v - e_v_prev) / dt

    if a_cmd > throttle_deadband:
        throttle_target = accel_to_throttle(a_cmd)
        brake_target = 0
    elif a_cmd < -brake_deadband:
        throttle_target = 0
        brake_target = decel_to_brake(-a_cmd)
    else:
        throttle_target = 0
        brake_target = 0

    # 9. 输入变化率限制
    steer = rate_limit(prev_steer, steer_target, steer_rate_limit(pred.speed), dt)
    throttle = rate_limit(prev_throttle, throttle_target, throttle_rate_limit, dt)
    brake = rate_limit(prev_brake, brake_target, brake_rate_limit, dt)

    # 10. 发送控制
    send_controls(steer, throttle, brake)

    # 11. 保存状态
    prev_steer = steer
    prev_throttle = throttle
    prev_brake = brake
    e_v_prev = e_v
```

---

## 11. 路线优化思路

人工飞驰圈只能作为初始路线。真正的路线优化需要赛道边界：

```text
左边界
右边界
中心线
初始 racing line
每个 s 位置允许的横向偏移范围
```

可以把优化路线表示成：

```text
R_opt(s) = centerline(s) + d(s) * normal(s)
```

其中：

```text
d(s) = 当前点相对中心线的横向偏移
```

优化变量是 `d(s)`。

---

### 11.1 初级路线优化目标

初期不要直接做最小圈速优化，可以先做最小曲率和平滑路线：

```text
minimize:
    w1 * sum(κ(s)^2)
  + w2 * sum((d'(s))^2)
  + w3 * sum((d''(s))^2)

subject to:
    left_bound(s) + margin <= d(s) <= right_bound(s) - margin
```

这样会自然产生更接近赛车线的：

```text
外 → 内 → 外
```

优先目标：

1. 减小曲率峰值
2. 减小曲率突变
3. 留出边界安全余量
4. 让速度规划更平滑

---

## 12. 推荐开发顺序

### 阶段 1：稳定完赛

目标：自动驾驶能稳定跑完一圈。

实现内容：

```text
人工线 R(s)
保守 v_ref(s)
Stanley 或 Pure Pursuit
方向 / 油门 / 刹车 rate limiter
```

不要急着追求圈速，先解决：

```text
不蛇形
不冲出赛道
不油刹互打
不在弯中乱修正
```

---

### 阶段 2：提升圈速

目标：逐步提高速度曲线。

实现内容：

```text
自动生成刹车点
自动生成弯中速度
出弯加速曲线
根据遥测估计抓地极限
```

调参重点：

```text
a_lat_max
brake_accel_limit
accel_limit
speed_preview_time
```

---

### 阶段 3：路线优化

目标：让车辆不再只复现人工线。

实现内容：

```text
赛道边界提取
中心线生成
最小曲率 racing line
安全 margin
```

---

### 阶段 4：极限驾驶

目标：进一步接近理论最快圈速。

可考虑：

```text
MPC
LMPC
轮胎模型
数据驱动动力学模型
分段学习制动点和出弯油门
```

---

## 13. 常见故障与调参表

| 现象 | 常见原因 | 处理 |
|---|---|---|
| 方向左右抽 | 前视距离太短、横向增益太大、路线噪声、延迟未补偿 | 增大 `Ld`，降低 `k_e`，平滑曲率，加预测 |
| 弯前冲出去 | `v_ref` 太高、刹车能力估计过强、刹车点太晚 | 降低 `a_lat_max`，降低 `brake_accel_limit`，增加速度预瞄 |
| 出弯太慢 | 弯中速度过低、加速限制太保守、油门映射太弱 | 提高出弯 `v_ref`，优化 throttle map |
| 油门刹车来回跳 | 没有死区 / 迟滞，速度 PID 太激进 | 加 deadband 和 hysteresis，降低 `Kp_v` |
| 直道也蛇形 | 路径点不平滑、最近点搜索跳点、方向增益过高 | 重采样，连续 `s` 搜索，降低方向修正 |
| apex 贴不上 | 前视距离太大，路线本身 apex 不对 | 降低低速 `Ld`，优化 racing line |
| 刹车时车身不稳 | 刹车输入变化太快，方向控制和刹车控制耦合不好 | 限制 brake rate，降低刹车初段冲击 |
| 弯中忽快忽慢 | `v_ref(s)` 不平滑，纵向控制增益太大 | 平滑速度曲线，降低 `Kp_v/Kd_v` |
| 出弯过早给油冲出赛道 | 目标速度预瞄过远，横向误差未参与纵向限制 | 横向误差大时限制油门 |

---

## 14. 初始参数建议

以下参数只适合作为起点，需要根据车辆、赛道、天气、胎温、TC/ABS 设置继续调。

| 参数 | 初始值 |
|---|---:|
| 轨迹采样间距 `ds` | 0.5m ~ 1.0m |
| Pure Pursuit `Lmin` | 4m |
| Pure Pursuit `Lmax` | 25m |
| Pure Pursuit `kv` | 0.25 ~ 0.5 |
| Stanley `k_e` | 0.3 ~ 1.5 |
| Stanley `v0` | 5.0 |
| 延迟补偿 `latency` | 0.03s ~ 0.08s |
| 油门死区 | +0.2 m/s² |
| 刹车死区 | -0.3 m/s² |
| 方向变化率限制 | 1.5 ~ 4.0 / s |
| 油门变化率限制 | 2.0 ~ 5.0 / s |
| 刹车变化率限制 | 3.0 ~ 8.0 / s |

---

## 15. 实现优先级

最高优先级：

```text
1. 人工圈转成弧长轨迹 R(s)
2. 路线重采样 + 样条平滑
3. 计算稳定的曲率 κ(s)
4. 生成目标速度 v_ref(s)
5. 用 Stanley 或 Pure Pursuit 做横向控制
6. 用目标速度控制油门和刹车
7. 对方向、油门、刹车加入 rate limiter
```

不建议一开始做：

```text
直接模仿人工 steer/throttle/brake
直接强化学习
直接上复杂 MPC
直接追求极限圈速
```

---

## 16. 一句话总结

不要让脚本学习“人怎么打方向、踩油门、踩刹车”。

应该让脚本学习并生成：

```text
一条平滑的 racing line
一条合理的目标速度曲线
一套稳定的横向和纵向控制器
```

这样才能同时改善：

```text
路线不优
油门刹车不平滑
方向控制不平滑
```

---

## 17. 参考资料

- R. C. Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, Carnegie Mellon University, 1992.  
  https://publications.ri.cmu.edu/storage/publications/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf

- G. M. Hoffmann et al., *Autonomous Automobile Trajectory Tracking for Off-Road Driving: Controller Design, Experimental Validation and Racing*, Stanford University.  
  https://ai.stanford.edu/~gabeh/papers/hoffmann_stanley_control07.pdf

- A. Liniger, A. Domahidi, M. Morari, *Optimization-based autonomous racing of 1:43 scale RC cars*, 2015.  
  https://arxiv.org/abs/1410.0715

- U. Rosolia and F. Borrelli, *Learning Model Predictive Control for Iterative Tasks. A Data-Driven Control Framework*, 2016.  
  https://arxiv.org/abs/1610.06534

- J. M. Snider, *Automatic Steering Methods for Autonomous Automobile Path Tracking*, Carnegie Mellon University, 2009.  
  https://publications.ri.cmu.edu/storage/publications/pub_files/2009/2/Automatic_Steering_Methods_for_Autonomous_Automobile_Path_Tracking.pdf
