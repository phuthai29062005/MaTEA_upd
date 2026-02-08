import numpy as np
import random

from benchmark import *

def crossover(tried, v1, j_rand, crossover_rate):

    for j in range(len(v1)):

        rate = np.random.uniform(0, 1)
        if rate <= crossover_rate or j == j_rand:
            tried[j] = v1[j]

    return tried
    
def calculate_fitness(task, i_idx):
    real_gen = task.copy()
    shift, dim, bounds = get_task_info(f"T{i_idx}")
    real_gen = bounds[0] + real_gen[:dim] * (bounds[1] - bounds[0])
    fitness = calculate_objective_function(f"T{i_idx}", real_gen, shift)
    return fitness

def DE(x, task, scalar_factor, crossover_rate):

    new_par = task.copy()
    new_fitness_arr = []
    shift, dim, bounds = get_task_info(f"T{x}")
    best_fit = 1e9
    
    for i in range(len(task)):

        u1 = np.random.randint(0, len(task))
        while(u1 == i):
            u1 = np.random.randint(0, len(task))
        v1 = task[i] + scalar_factor * (task[u1] - task[i])
        v1 = np.clip(v1, 0, 1)

        tried = task[i].copy()
        j_rand = np.random.randint(0, len(tried))
        tried = crossover(tried, v1, j_rand, crossover_rate)

        i_fitness = calculate_fitness(task[i], x)
        new_fitness = calculate_fitness(tried, x)

        if new_fitness < i_fitness:
            new_par[i] = tried
            new_fitness_arr.append([new_fitness, i])
        else:
            new_fitness_arr.append([i_fitness, i])

    new_fitness_arr.sort(key=lambda x: x[0])
    
    return new_par, new_fitness_arr 


# --- HÀM MỚI: DE CROSS TASK ---
def DE_best(i_idx, target_pop, source_pop, source_fitness_arr, scalar_factor, crossover_rate, k=5):
    """
    Lai con gốc (Target Pop) với con Top K của Task khác (Source Pop).
    """
    pop_size = len(target_pop)
    source_size = len(source_pop)
    new_par = [] # Sẽ chứa các con lai tạo được
    new_fitness_arr = [] 

    # 1. Tìm Top K index của Source Pop
    # Giả sử source_fitness_arr là list dạng [[fit, idx], ...] hoặc [fit, fit...]
    if isinstance(source_fitness_arr[0], (list, tuple)):
         # Đã có dạng [fit, idx], sort theo fit
         sorted_source = sorted(source_fitness_arr, key=lambda x: x[0])
         top_k_indices = [x[1] for x in sorted_source[:k]]
    else:
         # Dạng list thường
         top_k_indices = np.argsort(source_fitness_arr)[:k]

    # Để đảm bảo đủ 40 con (hoặc số lượng yêu cầu), ta lặp qua target_pop
    # Mỗi con trong target_pop sẽ thử lai với 1 con Top bên kia
    
    for i in range(pop_size):
        # Con gốc (Parent)
        x_target = target_pop[i] 
        
        # Chọn 1 con Leader từ Top K task kia
        leader_idx = np.random.choice(top_k_indices)
        x_leader = source_pop[leader_idx]
        
        # Chọn 2 con r1, r2 để tạo sai biệt (diversity)
        # Nên chọn r1, r2 từ Target Pop để giữ đặc tính địa phương (Step size phù hợp)
        idxs = [idx for idx in range(pop_size) if idx != i]
        r1, r2 = np.random.choice(idxs, 2, replace=False)
        
        # Mutation: Hướng về Leader
        # V = Leader + F * (r1 - r2) -> Nhảy đến vùng Leader, khám phá quanh đó
        diff = target_pop[r1] - target_pop[r2]
        v_mutant = x_leader + scalar_factor * diff
        
        v_mutant = np.clip(v_mutant, 0, 1)

        # Crossover: Lai con gốc với vector Mutant
        # Con nào không bị lai (giữ nguyên) thì vẫn là của x_target (Con gốc)
        tried = x_target.copy()
        j_rand = np.random.randint(0, len(tried))
        
        # Gọi hàm crossover
        child = crossover(tried, v_mutant, j_rand, crossover_rate)
        
        # Tính fitness (trên môi trường Target Task i_idx)
        child_fitness = calculate_fitness(child, i_idx)
        
        new_par.append(child)
        new_fitness_arr.append([child_fitness, i]) # Lưu index gốc để trace nếu cần

    # Sort kết quả để lát nữa main lấy 40 con tốt nhất
    # Lưu ý: new_par và new_fitness_arr đang khớp index với nhau theo thứ tự append
    # Ta cần gói chúng lại để sort
    combined = zip(new_fitness_arr, new_par)
    sorted_combined = sorted(combined, key=lambda x: x[0][0])
    
    # Tách ra lại
    sorted_fitness = [x[0] for x in sorted_combined]
    sorted_par = [x[1] for x in sorted_combined]

    return sorted_par, sorted_fitness