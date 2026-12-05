"""Traditional benchmark extracted unchanged from upstream commit a35f312.

Only the five numerical solver definitions are retained. The original neural
training notebook has been removed from the current repository.
"""
import numpy as np
import torch
import torch.optim as optim
import time
nx = 200

def solveIntegralk_vectorized(X, nx, x, lam):
    """向量化的 solveIntegralk 函数"""
    n = len(x)
    dx = x[1] - x[0]
    k = np.zeros((n, n))
    a = lam
    
    # 初始化最后一行
    k[n-2, n-2] = -(a[n-2] + a[n-1]) * dx / 4
    
    # 使用向量化计算主循环
    for m in range(1, n-1):
        j = n - 1 - m
        k[n-1, j-1] = 0
        k[j-1, j-1] = k[j, j] - dx/4.0 * (a[j-1] + a[j])
        k[j, j-1] = k[j, j] - dx/2 * a[j]
        
        if m > 1:
            i = n - 1 - np.arange(1, m)
            # 向量化计算内部点
            k[i, j-1] = (-k[i, j+1] + k[i+1, j] + k[i-1, j] + 
                         a[i] * (dx**2) * (k[i+1, j] + k[i-1, j]) / 2)
    
    k0 = k[0:2001:10, 0:2001:10]
    
    return k0

def solveIntegraldelta_vectorized(k, LAM, lam):
    """向量化的 solveIntegralGamma 函数"""
    n = len(lam)
    delta = np.zeros(n)
    dx = 0.005
    # 初始条件
    delta[0] = k[0, 0] ** 2 * LAM - (k[1, 1] - k[1, 0]) / dx * LAM
    
    # 主时间步循环 - 仍然需要循环，但内部是向量化的
    for i in range(n-1):
        coeff0 = 1 - 1 / 2.0 * k[i+1, i+1] * dx
        coeff1 = 1 / 2.0 * k[1, 0] * delta[0] * dx
        j = np.arange(1, i+1)
        coeff2 = sum(k[i+1, j] * delta[j]) * dx
        coeff3 = k[i+1, 0] * LAM *k[0, 0]
        coeff4 = (k[i+1, 1] - k[i+1, 0]) / dx * LAM

        delta[i+1] = (coeff1 + coeff2 + coeff3 - coeff4) / coeff0

    return delta

class Parameters:
    def __init__(self, p00):
        # 这些参数需要根据实际问题设置
        self.Lambda = 2.0  # Λ
        self.c = 2.4
        self.D = 1.0
        self.A = torch.tensor([[0.5, 0.0], [0.2, 0.7]], dtype=torch.float32)  # 2x2矩阵
        #self.p_x = torch.tensor([8.0, 8.0], dtype=torch.float32).unsqueeze(1)  # 2维列向量
        self.C = torch.tensor([6.5, 9.8], dtype=torch.float32)  # 2维行向量
        self.p1 = 0.02  # p1标量
        self.P00 = p00

class BatchShootingMethod:
    def __init__(self, params_list, delta_tensor, device='cuda'):
        self.params_list = params_list  # 参数列表，每个元素是一个Parameters实例
        self.delta_tensor = delta_tensor  # 形状: (batch_size, nx+1)
        self.device = torch.device(device if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        self.batch_size = len(params_list)
        
        # 将参数转换为批量张量
        self.Lambda = torch.tensor([p.Lambda for p in params_list], device=self.device).unsqueeze(-1).unsqueeze(-1)
        self.c = torch.tensor([p.c for p in params_list], device=self.device).unsqueeze(-1).unsqueeze(-1)
        self.D = torch.tensor([p.D for p in params_list], device=self.device).unsqueeze(-1).unsqueeze(-1)
        self.A = torch.stack([p.A for p in params_list]).to(self.device)  # (batch_size, 2, 2)
        #self.p_x = torch.stack([p.p_x for p in params_list]).to(self.device)  # (batch_size, 2, 1)
        self.C = torch.stack([p.C for p in params_list]).to(self.device)  # (batch_size, 2)
        self.p1 = torch.tensor([p.p1 for p in params_list], device=self.device).unsqueeze(-1)
        self.P00 = torch.tensor([p.P00 for p in params_list], device=self.device).unsqueeze(-1)
    
    def equations(self, x, L_w, L_w_dot, L_v, L_w0, L_v0, idx):
        """定义微分方程 - 批量版本"""
        batch_size = L_w.shape[0]
        
        # L_v方程: L_v_dot = D * L_v * A
        # L_v形状: (batch_size, 2), A形状: (batch_size, 2, 2)
        # 使用torch.bmm进行批量矩阵乘法
        L_v_reshaped = L_v.unsqueeze(1)  # (batch_size, 1, 2)
        A_reshaped = self.A  # (batch_size, 2, 2)
        L_v_dot_product = torch.bmm(L_v_reshaped, A_reshaped)  # (batch_size, 1, 2)
        L_v_dot = self.D * L_v_dot_product  # (batch_size, 1, 2)
        L_v_dot = L_v_dot.squeeze()
        
        # L_w方程
        # 获取当前x位置的delta值
        delta_i = self.delta_tensor[:, idx].unsqueeze(-1)  # (batch_size, 1)
        
        # L_w * A
        L_w_reshaped = L_w.unsqueeze(1)  # (batch_size, 1, 2)
        L_w_A = torch.bmm(L_w_reshaped, A_reshaped).squeeze(1)  # (batch_size, 2)
        
        # L_w * p_x * L_v0
        # 首先计算 L_w * p_x
        #L_w_px = torch.bmm(L_w_reshaped, self.p_x).squeeze(1)  # (batch_size, 1)
        # 然后乘以 L_v0 (broadcast)
        #L_w_px_L_v0 = L_w_px * L_v0  # (batch_size, 2)
        
        # 计算L_w的二阶导数
        L_w_ddot = (1/torch.sum(self.Lambda, dim=2)) * (
            torch.sum(self.c, dim=2) * L_w + 
            delta_i * L_w0 +
            L_w_A
        )
        
        return L_w_ddot, L_v_dot
    
    def integrate(self, initial_guesses, n_steps=nx+1):
        """使用数值积分方法求解ODE - 批量版本"""
        batch_size = initial_guesses.shape[0]
        
        # 初始猜测值分解
        L_w0 = initial_guesses[:, :2]  # (batch_size, 2)
        L_v0 = initial_guesses[:, 2:4]  # (batch_size, 2)
        L_w_dot0 = self.P00 * L_w0 - self.p1 * L_v0  # (batch_size, 2)
        
        # 创建积分网格
        x_grid = torch.linspace(0, 1, n_steps, device=self.device)
        dx = x_grid[1] - x_grid[0]
        
        # 初始化状态变量
        L_w = torch.zeros((batch_size, n_steps, 2), device=self.device)
        L_w_dot = torch.zeros((batch_size, n_steps, 2), device=self.device)
        L_v = torch.zeros((batch_size, n_steps, 2), device=self.device)
        
        # 设置初始条件
        L_w[:, 0] = L_w0
        L_w_dot[:, 0] = L_w_dot0
        L_v[:, 0] = L_v0
        
        # 数值积分（使用欧拉法）
        for i in range(n_steps-1):
            L_w_ddot_i, L_v_dot_i = self.equations(
                x_grid[i], 
                L_w[:, i], 
                L_w_dot[:, i], 
                L_v[:, i], 
                L_w0, 
                L_v0, 
                i
            )
            
            # 欧拉法更新
            L_w_dot[:, i+1] = L_w_dot[:, i] + L_w_ddot_i * dx
            L_w[:, i+1] = L_w[:, i] + L_w_dot[:, i] * dx
            L_v[:, i+1] = L_v[:, i] + L_v_dot_i * dx
        
        return x_grid, L_w, L_w_dot, L_v
    
    def boundary_residuals(self, initial_guesses):
        """计算边界条件残差 - 批量版本"""
        _, L_w, _, L_v = self.integrate(initial_guesses)
        
        # 提取边界值
        L_w_1 = L_w[:, -1]  # (batch_size, 2)
        L_v_1 = L_v[:, -1]  # (batch_size, 2)
        L_w_0 = L_w[:, 0]   # (batch_size, 2)
        
        # 边界条件残差
        # 1. L_w(1) = 0
        res1 = torch.norm(L_w_1, dim=1)  # (batch_size,)
        
        # 2. L_v(1) = L_w(0) + C
        target = L_w_0 + self.C  # (batch_size, 2)
        res2 = torch.norm(L_v_1 - target, dim=1)  # (batch_size,)
        
        return torch.stack([res1, res2], dim=1)  # (batch_size, 2)
    
    def solve_batch(self, initial_guesses=None, lr=0.01, max_iter=1000, batch_size=None):
        """使用优化方法求解打靶法 - 批量版本"""
        if batch_size is None:
            batch_size = self.batch_size
        
        if initial_guesses is None:
            # 随机初始猜测（4个参数：L_w(0)[2], L_v(0)[2]）
            initial_guesses = torch.randn(batch_size, 4, device=self.device, requires_grad=True)
        else:
            initial_guesses = torch.tensor(initial_guesses, device=self.device, 
                                           dtype=torch.float32, requires_grad=True)
        
        optimizer = optim.Adam([initial_guesses], lr=lr, weight_decay=1e-8)
        starttime = time.time()
        
        for epoch in range(max_iter):
            optimizer.zero_grad()
            
            # 计算边界残差
            residuals = self.boundary_residuals(initial_guesses)  # (batch_size, 2)
            loss = torch.mean(residuals**2)  # 最小化残差平方和
            
            loss.backward()
            optimizer.step()
            
            if epoch % 100 == 0:
                print(f'Epoch {epoch}, Loss: {loss.item():.6f}, Time: {time.time() - starttime:.2f}s')
                
            if loss.item() < 1e-7:
                print(f'Converged at epoch {epoch}')
                break
        
        return initial_guesses.detach()

def process_all_samples(deltaarr, karr, batch_size=100, use_gpu=True):
    """处理所有样本的主函数"""
    device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    num_samples = deltaarr.shape[0]
    p00_all = karr[:, 0]
    
    # 将delta数据转换为张量
    delta_tensor = torch.tensor(deltaarr, dtype=torch.float32).to(device)
    
    # 存储所有样本的结果
    all_L_w = np.zeros((num_samples, nx+1, 2))
    all_L_v = np.zeros((num_samples, nx+1, 2))
    all_solutions = np.zeros((num_samples, 4))  # 存储初始猜测解
    
    # 分批处理
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_samples)
        current_batch_size = end_idx - start_idx
        
        print(f"\nProcessing batch {batch_idx+1}/{num_batches}, samples {start_idx} to {end_idx-1}")
        
        # 为当前批次创建参数
        params_list = []
        for i in range(start_idx, end_idx):
            params_list.append(Parameters(p00_all[i]))
        
        # 创建批次射击方法实例
        batch_shooter = BatchShootingMethod(
            params_list, 
            delta_tensor[start_idx:end_idx],
            device=device
        )
        
        # 初始猜测（可以基于之前批次的结果进行调整）
        if batch_idx == 0:
            init_guesses = 1.0 * torch.ones(current_batch_size, 4, device=device)
        else:
            # 使用前一批次的平均解作为当前批次的初始猜测
            avg_solution = np.mean(all_solutions[:start_idx], axis=0)
            init_guesses = torch.tensor([avg_solution] * current_batch_size, device=device)
        
        # 求解
        solutions = batch_shooter.solve_batch(
            initial_guesses=init_guesses,
            lr=0.1,
            max_iter=10000
        )
        
        # 获取积分结果
        x_grid, L_w, L_w_dot, L_v = batch_shooter.integrate(solutions)
        
        # 存储结果
        all_L_w[start_idx:end_idx] = L_w.detach().cpu().numpy()
        all_L_v[start_idx:end_idx] = L_v.detach().cpu().numpy()
        all_solutions[start_idx:end_idx] = solutions.detach().cpu().numpy()
        
        # 打印当前批次的一些信息
        print(f"Batch {batch_idx+1} completed. Mean L_w(1) norm: {np.mean(np.linalg.norm(all_L_w[start_idx:end_idx, -1], axis=1)):.6f}")
        print(f"Mean L_v(1) norm: {np.mean(np.linalg.norm(all_L_v[start_idx:end_idx, -1], axis=1)):.6f}")
        
        # 释放GPU内存
        if device == 'cuda':
            torch.cuda.empty_cache()
    
    return all_L_w, all_L_v, all_solutions
