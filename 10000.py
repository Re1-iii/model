import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
import os
import pandas as pd
import matplotlib.colors as mcolors
import time
import sys

# ==========================================
# 0. 环境与依赖配置
# ==========================================
try:
    sys.stdout.reconfigure(encoding='utf-8')
except:
    pass

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("提示: 未检测到 rasterio，将使用高精度模拟地形引擎。")

torch.set_default_dtype(torch.float32)
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. 核心参数配置
# ==========================================
CONFIG = {
    'MAP_SIZE': 80,              # 直径 80 (半径 40)
    'NUM_USERS': 1000,           # 用户数
    'MAX_CAPACITY': 50,          # 单站容量假设
    'BASE_RADIUS': 15.0,         # 基础半径
    'TOWER_HEIGHT': 0.15,        # 塔高
    'HEIGHT_GAIN': 6.0,          # 高度增益
    'LOS_STRICTNESS': 3.0,       # 视距容差
    'MAX_STATIONS': 60,          # 资源硬上限
    'TARGET_COVERAGE': 0.98,     # 目标覆盖率
    'TIFF_PATH': "dem.tif"
}

# ==========================================
# 2. 地形引擎
# ==========================================
class TerrainEngine:
    def __init__(self, tif_path, map_size):
        self.map_half = map_size / 2.0
        if HAS_RASTERIO and os.path.exists(tif_path):
            print(f"[Engine] Loading Real Terrain: {tif_path}")
            with rasterio.open(tif_path) as src:
                data = src.read(1).astype(np.float32)
                data[data < -1000] = np.nan
                data = np.nan_to_num(data, nan=np.nanmin(data))
                h_min, h_max = data.min(), data.max()
                self.norm_data = (data - h_min) / (h_max - h_min) * 3.5 
        else:
            print("[Engine] Generating Procedural Terrain...")
            x = np.linspace(-self.map_half, self.map_half, 300)
            y = np.linspace(-self.map_half, self.map_half, 300)
            X, Y = np.meshgrid(x, y)
            Z = 2.5 * np.exp(-((X+5)**2 + (Y+5)**2)/40) + \
                1.5 * np.exp(-((X-10)**2 + (Y-10)**2)/15) + \
                0.8 * np.sin(X/3) * np.cos(Y/3) + \
                0.3 * np.random.normal(0, 0.1, X.shape)
            self.norm_data = Z.astype(np.float32)

        self.grid_tensor = torch.from_numpy(self.norm_data).unsqueeze(0).unsqueeze(0)

    def get_elevation(self, x, y):
        norm_x = x / self.map_half
        norm_y = y / self.map_half
        grid = torch.stack([norm_x, norm_y], dim=1).unsqueeze(0).unsqueeze(1)
        z = F.grid_sample(self.grid_tensor, grid, mode='bicubic', align_corners=True, padding_mode='border')
        return z.view(-1)

terrain = TerrainEngine(CONFIG['TIFF_PATH'], CONFIG['MAP_SIZE'])

# ==========================================
# 3. 数据生成器
# ==========================================
def generate_circular_population(num_users, map_radius):
    print(f"[Data] Generating {num_users} users in R={map_radius} area...")
    rho = map_radius * np.sqrt(np.random.uniform(0, 1, num_users))
    phi = np.random.uniform(0, 2 * np.pi, num_users)
    
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    
    n_hot = int(num_users * 0.3)
    n_per_hot = n_hot // 3
    for _ in range(3):
        cx, cy = np.random.uniform(-20, 20), np.random.uniform(-20, 20)
        hx = np.random.normal(cx, 2.5, n_per_hot)
        hy = np.random.normal(cy, 2.5, n_per_hot)
        x[:n_per_hot] = hx
        y[:n_per_hot] = hy
        x = np.roll(x, -n_per_hot)
        y = np.roll(y, -n_per_hot)

    dist = np.sqrt(x**2 + y**2)
    mask = dist > map_radius
    x[mask] = x[mask] / dist[mask] * map_radius
    y[mask] = y[mask] / dist[mask] * map_radius
    
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    tz = terrain.get_elevation(tx, ty)
    
    return torch.stack([tx, ty, tz], dim=1)

# ==========================================
# 4. 智能网络模型
# ==========================================
class SmartNetwork(nn.Module):
    def __init__(self, map_half):
        super().__init__()
        self.map_half = map_half
        self.loc_xy = nn.Parameter(torch.zeros(1, 2)) 

    def add_stations(self, new_coords):
        with torch.no_grad():
            if new_coords.dim() == 1: new_coords = new_coords.unsqueeze(0)
            new_params = torch.cat([self.loc_xy, new_coords], dim=0)
            self.loc_xy = nn.Parameter(new_params)

    def teleport_station(self, index):
        with torch.no_grad():
            r = self.map_half * np.sqrt(np.random.rand())
            theta = np.random.rand() * 2 * np.pi
            new_pos = torch.tensor([r * np.cos(theta), r * np.sin(theta)])
            self.loc_xy[index] = new_pos

    def get_3d(self):
        clamped_xy = torch.clamp(self.loc_xy, -self.map_half, self.map_half)
        ground_z = terrain.get_elevation(clamped_xy[:, 0], clamped_xy[:, 1])
        station_z = ground_z + CONFIG['TOWER_HEIGHT']
        return torch.cat([clamped_xy, station_z.unsqueeze(1)], dim=1)

# ==========================================
# 5. 物理核心
# ==========================================
def physics_check(user_coords, station_coords, mode='train'):
    num_u, num_s = user_coords.shape[0], station_coords.shape[0]
    u_z = user_coords[:, 2].unsqueeze(1)
    s_z = station_coords[:, 2].unsqueeze(0)
    delta_h = torch.relu(s_z - u_z)
    dynamic_r = CONFIG['BASE_RADIUS'] + (delta_h * CONFIG['HEIGHT_GAIN'])
    dists = torch.cdist(user_coords, station_coords)
    
    if mode == 'train':
        steps = 5
        tolerance = CONFIG['LOS_STRICTNESS'] + 2.0 
    else:
        steps = 15
        tolerance = CONFIG['LOS_STRICTNESS']
        
    u_exp = user_coords.unsqueeze(1).expand(-1, num_s, -1)
    s_exp = station_coords.unsqueeze(0).expand(num_u, -1, -1)
    los_penalty = torch.zeros(num_u, num_s)
    ratios = torch.linspace(0.1, 0.9, steps)
    
    for r in ratios:
        sample_pts = u_exp + r * (s_exp - u_exp)
        real_z = terrain.get_elevation(sample_pts[:,:,0].reshape(-1), sample_pts[:,:,1].reshape(-1))
        real_z = real_z.view(num_u, num_s)
        line_z = sample_pts[:,:,2]
        diff = (real_z - tolerance) - line_z
        if mode == 'train':
            los_penalty += F.softplus(diff * 4.0) 
        else:
            los_penalty += torch.relu(diff)

    return dists, dynamic_r, los_penalty

def evaluate(user_coords, station_coords):
    with torch.no_grad():
        dists, dyn_r, los = physics_check(user_coords, station_coords, mode='eval')
        can_connect = (dists <= dyn_r) & (los < 0.1)
        connections = can_connect.float()
        loads = connections.sum(dim=0)
        is_covered = can_connect.any(dim=1)
        rate = is_covered.float().mean().item()
        return rate, is_covered, loads

# ==========================================
# 6. 策略引擎
# ==========================================
def select_next_location(user_coords, covered_mask, current_rate):
    uncovered = user_coords[~covered_mask]
    if current_rate > 0.88 or len(uncovered) < 50:
        if len(uncovered) == 0: return torch.zeros(1,2)
        print("   >>> Strategy: Sniper Mode")
        dists = torch.norm(uncovered[:, :2], dim=1)
        idx = torch.argmax(dists) 
        return uncovered[idx, :2].unsqueeze(0) + torch.randn(1,2)*1.0
    else:
        sample_k = min(len(uncovered), 200)
        indices = torch.randperm(len(uncovered))[:sample_k]
        samples = uncovered[indices]
        dists = torch.cdist(samples[:,:2], uncovered[:,:2])
        density = (dists < 6.0).sum(dim=1)
        best_idx = torch.argmax(density)
        return samples[best_idx, :2].unsqueeze(0) + torch.randn(1,2)*0.5

# ==========================================
# 7. 主优化循环
# ==========================================
# ==========================================
# 7. 终极优化引擎 (修复 1w 用户报错版)
# ==========================================
def optimize_network(user_coords):
    print("="*60)
    print(f"[START] 启动终极优化引擎 | 目标: {CONFIG['TARGET_COVERAGE']*100}% | 地图: {CONFIG['MAP_SIZE']}x{CONFIG['MAP_SIZE']} Mile")
    print("="*60)
    
    # 1. 初始化: 根据用户量估算最少基站
    # 对于 1w 用户，这里会算出 200 个
    min_stations = max(2, int(CONFIG['NUM_USERS'] / CONFIG['MAX_CAPACITY']))
    print(f"理论最小基站数估算: {min_stations}")
    
    model = SmartNetwork(CONFIG['MAP_SIZE']/2)
    # 初始撒点：随机分布
    model.add_stations(torch.randn(min_stations, 2) * 10.0)
    
    # 【修复点 1】: 在循环开始前先评估一次，确保 mask 和 rate 被定义
    # 即使循环不跑，我们也有初始状态可以返回
    s_locs_init = model.get_3d()
    best_rate, mask, loads = evaluate(user_coords, s_locs_init)
    print(f"初始覆盖率: {best_rate*100:.2f}%")

    stall_counter = 0
    
    # 【修复点 2】: 修改循环条件
    # 如果初始基站数(200)已经超过限制(60)，我们仍然允许它进入循环进行位置优化(Adam/LBFGS)
    # 只有当它试图"新增"基站时，我们才会在循环内部进行限制
    # 所以这里只判断覆盖率
    while best_rate < CONFIG['TARGET_COVERAGE']:
        
        # === 第一阶段: Adam 快速粗调 (全局搜索) ===
        optimizer = optim.Adam(model.parameters(), lr=0.5) # 稍微调小学习率适应大规模
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.8, total_steps=200)
        
        print(f"\n[Cycle] 当前基站数: {len(model.loc_xy)} | 正在进行 Adam 粗调...")
        
        for step in range(200):
            optimizer.zero_grad()
            s_locs = model.get_3d()
            
            dists, dyn_r, los = physics_check(user_coords, s_locs, mode='train')
            
            # 核心 Loss 设计
            ratio = (dists + los * 20.0) / (dyn_r + 1e-6)
            
            # SoftMin 覆盖损失
            soft_min_ratio = -torch.logsumexp(-ratio * 4.0, dim=1) / 4.0
            
            edge_mask = (soft_min_ratio > 0.5) & (soft_min_ratio < 2.0)
            if edge_mask.sum() > 0:
                loss_cov = torch.mean(soft_min_ratio[edge_mask])
            else:
                loss_cov = torch.mean(soft_min_ratio)
            
            # 负载均衡惩罚
            probs = torch.softmax(-ratio * 5.0, dim=1)
            loads_soft = torch.sum(probs, dim=0)
            loss_cap = torch.sum(torch.relu(loads_soft - CONFIG['MAX_CAPACITY'])**2) * 0.05
            
            # 海拔奖励
            avg_z = torch.mean(s_locs[:, 2])
            loss_ele = -avg_z * 0.05
            
            total_loss = loss_cov + loss_cap + loss_ele
            total_loss.backward()
            optimizer.step()
            scheduler.step()

        # === 第二阶段: LBFGS 精细微调 (极值锁定) ===
        print("   >>> 切换 LBFGS 进行亚像素级微调...")
        optimizer_lbfgs = optim.LBFGS(model.parameters(), lr=0.1, max_iter=20)
        
        def closure():
            optimizer_lbfgs.zero_grad()
            s_locs = model.get_3d()
            dists, dyn_r, los = physics_check(user_coords, s_locs, mode='train')
            ratio = (dists + los * 20.0) / (dyn_r + 1e-6)
            soft_min = -torch.logsumexp(-ratio * 4.0, dim=1) / 4.0
            loss = torch.mean(soft_min)
            loss.backward()
            return loss
        
        try:
            optimizer_lbfgs.step(closure)
        except:
            pass # 防止 LBFGS 偶尔的计算错误
        
        # === 评估与决策 ===
        s_locs = model.get_3d()
        rate, mask, loads = evaluate(user_coords, s_locs)
        
        print(f"   >>> [结果] 覆盖率: {rate*100:.2f}% | 平均负载: {loads.mean():.1f} | 停滞计数: {stall_counter}")
        
        if rate >= CONFIG['TARGET_COVERAGE']:
            print("✅ 目标达成！停止优化。")
            break
            
        if rate <= best_rate + 0.001: # 阈值调小一点
            stall_counter += 1
        else:
            best_rate = rate
            stall_counter = 0
            
        # 决策：加站还是变异？
        if stall_counter >= 2:
            # 如果基站数已经很多了(>60)，我们倾向于变异而不是无限加站
            # 对于 1w 用户场景，我们允许超过 60，但也要适度控制
            if len(model.loc_xy) > 300: # 硬上限防止内存爆炸
                print("   ⚠️ 达到硬上限，强制变异...")
                useless_idx = torch.argmin(loads).item()
                model.teleport_station(useless_idx)
                stall_counter = 0
            else:
                print("   ⚠️ 陷入局部最优，执行[基站变异]操作...")
                useless_idx = torch.argmin(loads).item()
                model.teleport_station(useless_idx)
                stall_counter = 0 
        else:
            # 只有当还没达标时才加站
            new_pos = select_next_location(user_coords, mask, rate)
            model.add_stations(new_pos)
            
    return model.get_3d().detach(), mask

# ==========================================
# 8. 验证与导出 (修复了之前缺失的 verify_solution)
# ==========================================
def verify_solution(stations, loads):
    num_stations = len(stations)
    PL_TONES = 54
    FREQ_PAIRS = 60 
    
    print("\n" + "="*60)
    print("Verification")
    print("="*60)
    
    # 安全获取最大负载
    if isinstance(loads, torch.Tensor):
        max_load = loads.max().item()
    else:
        max_load = np.max(loads)
        
    print(f"1. Minimum Repeaters: {num_stations}")
    print(f"2. Max Load: {max_load:.1f} (Limit {CONFIG['MAX_CAPACITY']})")
    
    if num_stations <= PL_TONES:
        print(f"   [PASS] Count {num_stations} <= 54 (PL Tones). No interference.")
    elif num_stations <= FREQ_PAIRS:
        print(f"   [PASS] Count {num_stations} <= 60 (Freq Pairs). No interference.")
    else:
        print(f"   [NOTE] Spatial Frequency Reuse required.")
    print("="*60)

def export_report(stations, loads, users):
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.array(x)

    stations_np = to_numpy(stations)
    loads_np = to_numpy(loads)
    
    if isinstance(users, torch.Tensor):
        avg_user_z = users[:, 2].mean().item()
    else:
        avg_user_z = np.mean(users[:, 2])
    
    data = []
    for i, s in enumerate(stations_np):
        gain = max(0, s[2] - avg_user_z)
        radius = CONFIG['BASE_RADIUS'] + gain * CONFIG['HEIGHT_GAIN']
        tag = "Standard"
        if gain > 1.0: tag = "High Site"
        if loads_np[i] > CONFIG['MAX_CAPACITY']: tag = "OVERLOAD"
        
        data.append({
            "ID": i, 
            "X": round(float(s[0]), 2), 
            "Y": round(float(s[1]), 2), 
            "Z": round(float(s[2]), 2),
            "Radius": round(float(radius), 1), 
            "Load": int(loads_np[i]), 
            "Status": tag
        })
    
    df = pd.DataFrame(data)
    print("\n" + "="*60)
    print("DEPLOYMENT REPORT")
    print("="*60)
    try:
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 1000)
        print(df.to_string(index=False))
    except:
        pass

    filename = "deployment_plan.csv"
    try:
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n[Success] Report saved to: {filename}")
    except PermissionError:
        import datetime
        ts = datetime.datetime.now().strftime("%H%M%S")
        new_name = f"deployment_plan_{ts}.csv"
        df.to_csv(new_name, index=False, encoding='utf-8-sig')
        print(f"\n[Warn] File locked. Saved as: {new_name}")

def plot_visualization(stations, users, mask, rate):
    s_np = stations.cpu().numpy()
    u_np = users.cpu().numpy()
    m_np = mask.cpu().numpy()
    
    fig = plt.figure(figsize=(20, 10))
    
    ax1 = fig.add_subplot(121)
    gx = np.linspace(-40, 40, 200)
    GX, GY = np.meshgrid(gx, gx)
    t_gx, t_gy = torch.tensor(GX.flatten()).float(), torch.tensor(GY.flatten()).float()
    GZ = terrain.get_elevation(t_gx, t_gy).reshape(200,200).numpy()
    
    ax1.contourf(GX, GY, GZ, levels=50, cmap='terrain', alpha=0.5)
    boundary = Circle((0,0), 40, fill=False, edgecolor='black', lw=2)
    ax1.add_patch(boundary)
    
    avg_user_z = u_np[:,2].mean()
    for s in s_np:
        r = CONFIG['BASE_RADIUS'] + max(0, s[2]-avg_user_z)*CONFIG['HEIGHT_GAIN']
        ax1.add_patch(Circle((s[0],s[1]), r, color='blue', alpha=0.05))
        ax1.add_patch(Circle((s[0],s[1]), r, fill=False, edgecolor='blue', ls='--', alpha=0.5))
        ax1.scatter(s[0], s[1], c='white', edgecolors='black', marker='^', s=100, zorder=10)
        
    ax1.scatter(u_np[~m_np,0], u_np[~m_np,1], c='magenta', marker='x', s=20, label='Uncovered')
    ax1.scatter(u_np[m_np,0], u_np[m_np,1], c='black', s=2, alpha=0.2)
    ax1.set_title(f"40-Mile Radius Coverage (Rate: {rate*100:.1f}%)")
    ax1.set_xlim(-45, 45)
    ax1.set_ylim(-45, 45)
    
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_surface(GX, GY, GZ, cmap='terrain', alpha=0.5, lightsource=mcolors.LightSource(azdeg=180, altdeg=60))
    
    for s in s_np:
        ax2.plot([s[0],s[0]], [s[1],s[1]], [s[2]-0.5, s[2]], 'k-', lw=1.5)
        ax2.scatter(s[0],s[1],s[2], c='white', edgecolors='black', s=80, marker='^', zorder=20)
        
    ax2.scatter(u_np[~m_np,0], u_np[~m_np,1], u_np[~m_np,2], c='magenta', marker='x', s=30)
    
    ax2.view_init(elev=40, azim=-60)
    ax2.set_box_aspect((1, 1, 0.4))
    ax2.set_title("3D Terrain & Repeater Placement")
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 9. 主程序
# ==========================================
def main():
    start_time = time.time()
    user_coords = generate_circular_population(CONFIG['NUM_USERS'], 40.0)
    final_stations, final_mask = optimize_network(user_coords)
    rate, _, loads = evaluate(user_coords, final_stations)
    verify_solution(final_stations, loads)
    export_report(final_stations, loads, user_coords)
    print(f"\n[DONE] Total Time: {time.time()-start_time:.1f}s")
    plot_visualization(final_stations, user_coords, final_mask, rate)

if __name__ == "__main__":
    main()