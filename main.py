import numpy as np
import random

from DE import *
from KLD import caculate_similarity
from benchmark import *

# --- HÀM GHI LOG FITNESS (GIỮ NGUYÊN) ---
def log_to_file(fitness):
    with open("MaTEA_upd.txt", "a") as f:
        fit_str = ", ".join([f"{x:.4f}" for x in fitness])
        f.write(f"{fit_str}\n")

def clear_old_logs():
    with open("MaTEA_upd.txt", "w") as f:
        f.write("Fitness Log\n")

# --- HÀM GHI LOG BEST GEN (ĐÃ SỬA: DENORMALIZE) ---
def clear_best_gen_log():
    with open("best_gen.txt", "w") as f:
        f.write("Log Best Genomes per 100 Generations (Real Values)\n")

def log_best_gen(gen, best_genes_dict):
    """
    Ghi lại bộ gen tốt nhất đã được giải mã về giá trị thực
    """
    with open("best_gen.txt", "a") as f:
        f.write(f"--- Generation {gen} ---\n")
        
        # Sắp xếp theo Task ID để in cho đẹp
        sorted_tasks = sorted(best_genes_dict.keys())
        
        for t_id in sorted_tasks:
            gene_norm = best_genes_dict[t_id]
            
            # 1. Lấy thông tin miền giá trị thực của Task này
            _, dim, bounds = get_task_info(f"T{t_id}")
            
            # 2. Cắt vector về đúng số chiều của Task (bỏ phần thừa do padding dim_max)
            # Lưu ý: gene_norm đang là numpy array
            gene_valid = gene_norm[:dim]
            
            # 3. Giải mã (Denormalize): Real = Lower + Norm * (Upper - Lower)
            real_gene = bounds[0] + gene_valid * (bounds[1] - bounds[0])
            
            # 4. Ghi vào file
            gene_str = ", ".join([f"{x:.4f}" for x in real_gene])
            f.write(f"Task {t_id} (D={dim}): [{gene_str}]\n")
            
        f.write("\n")

def calculate_fitness(task, i_idx):
    real_gen = task.copy()
    shift, dim, bounds = get_task_info(f"T{i_idx}")
    real_gen = bounds[0] + real_gen[:dim] * (bounds[1] - bounds[0])
    fitness = calculate_objective_function(f"T{i_idx}", real_gen, shift)
    return fitness

def MaTEA():
    # Xóa log cũ
    clear_old_logs()
    clear_best_gen_log()
    
    num_task = 10
    population = 100
    reward_rate = 0.8
    p = 0.8
    generation = 3000
    
    avg_fitness = np.zeros((generation + 1, num_task + 1))
    
    dim_max = 0
    for i in range(1, num_task + 1):
        _, dim, _ = get_task_info(f"T{i}")
        if dim > dim_max:
            dim_max = dim
    
    seed = 1
    for test in range(seed):
        print(f"Starting Run {test + 1}/{seed}...")
        
        task = [[] for _ in range(num_task + 1)]
        fitness_arr = [[] for _ in range(num_task + 1)]
        
        rewards = np.ones((num_task + 1, num_task + 1))
        scores = np.zeros((num_task + 1, num_task + 1))
        history_fitness = [float('inf') for _ in range(num_task + 1)]
        
        # 1. Khởi tạo quần thể
        for i in range(1, num_task + 1):
            _, dim, _ = get_task_info(f"T{i}")
            task[i] = np.random.uniform(0, 1, (population, dim_max))
            
            for j in range(population):
                fitness = calculate_fitness(task[i][j], i)
                fitness_arr[i].append([fitness, j]) 
                if fitness < history_fitness[i]:
                    history_fitness[i] = fitness

            fitness_arr[i].sort(key=lambda x: x[0])

        # 2. Vòng lặp tiến hóa
        for gen in range(generation):
            clean_history = [float(x) for x in history_fitness]
            
            # --- LOGIC GHI FILE BEST GEN ---
            if gen % 100 == 0:
                # 1. Reset Rewards
                if gen > 0:
                    rewards = np.ones((num_task + 1, num_task + 1))
                    scores = np.zeros((num_task + 1, num_task + 1))
                
                print(f"Gen {gen}: Saving best genes & Reset rewards.")
                
                # 2. Thu thập Best Gen (vẫn ở dạng [0,1])
                current_best_genes = {}
                for t in range(1, num_task + 1):
                    best_idx = fitness_arr[t][0][1]
                    best_vec = task[t][best_idx]
                    current_best_genes[t] = best_vec
                
                # 3. Ghi vào file (Hàm này sẽ tự giải mã ra số thực)
                log_best_gen(gen, current_best_genes)

            # --- Bắt đầu xử lý từng Task ---
            for i_idx in range(1, num_task + 1):
                new_child = []
                best_fitness_in_gen = fitness_arr[i_idx][0][0] 

                # A. 10% Elite
                for k in range(10):
                    ind_idx = fitness_arr[i_idx][k][1]
                    new_child.append(task[i_idx][ind_idx].copy())
                
                # B. 50% Self-Evolution
                crossover_rate = 0.5
                scalar_factor = np.random.uniform(0.7, 0.9)
                self_task_res, self_fitness_res = DE(i_idx, task[i_idx], scalar_factor, crossover_rate)
                
                if self_fitness_res[0][0] < best_fitness_in_gen:
                    best_fitness_in_gen = self_fitness_res[0][0]
                
                for k in range(50):
                    ind_idx = self_fitness_res[k][1]
                    new_child.append(self_task_res[ind_idx].copy())
                
                # C. 40% Cross-Task
                crossover_rate = 0.5
                scalar_factor = np.random.uniform(0.1, 0.3)
                
                # Tính Score
                Probability = []
                for j_idx in range(1, num_task + 1):
                    if i_idx == j_idx: continue
                    matrix_i = np.array(task[i_idx])
                    matrix_j = np.array(task[j_idx])
                    sim = caculate_similarity(matrix_i, matrix_j)
                    scores[i_idx][j_idx] = p * scores[i_idx][j_idx] + rewards[i_idx][j_idx] * np.exp(-sim)
                    if scores[i_idx][j_idx] < 0: scores[i_idx][j_idx] = 0.0
                    
                total_score = np.sum(scores[i_idx])
                candidates = []
                probs_clean = []
                
                if total_score == 0:
                    for t in range(1, num_task + 1):
                        if t != i_idx:
                            candidates.append(t)
                            probs_clean.append(1.0)
                    probs_clean = np.array(probs_clean) / np.sum(probs_clean)
                else:
                    for j_idx in range(1, num_task + 1):
                        if i_idx != j_idx:
                            candidates.append(j_idx)
                            probs_clean.append(scores[i_idx][j_idx] / total_score)
                
                selected_task = np.random.choice(candidates, p=probs_clean)

                cross_task_res, cross_fitness_res = DE_best(
                    i_idx, 
                    task[i_idx], 
                    task[selected_task], 
                    fitness_arr[selected_task], 
                    scalar_factor, 
                    crossover_rate,
                    k=5
                )

                best_cross_fit = cross_fitness_res[0][0]
                if best_cross_fit < history_fitness[i_idx]:
                    rewards[i_idx][selected_task] /= reward_rate
                    if best_cross_fit < history_fitness[i_idx]:
                         history_fitness[i_idx] = best_cross_fit
                else:
                    rewards[i_idx][selected_task] *= reward_rate
                
                if best_cross_fit < best_fitness_in_gen:
                    best_fitness_in_gen = best_cross_fit
                
                for k in range(40):
                    new_child.append(cross_task_res[k].copy())
                
                # Cập nhật quần thể
                task[i_idx] = np.array(new_child)
                fitness_arr[i_idx] = []
                for j in range(population):
                    fitness = calculate_fitness(task[i_idx][j], i_idx)
                    fitness_arr[i_idx].append([fitness, j]) 
                
                fitness_arr[i_idx].sort(key=lambda x: x[0])
                if fitness_arr[i_idx][0][0] < history_fitness[i_idx]:
                     history_fitness[i_idx] = fitness_arr[i_idx][0][0]
                clean_history[i_idx] = history_fitness[i_idx]

            avg_fitness[gen, 1:] += clean_history[1:]
                    
    avg_fitness_matrix = avg_fitness / seed
    for i in range(generation + 1):
        log_to_file(avg_fitness_matrix[i, 1:].tolist())
    
if __name__ == "__main__":
    MaTEA()