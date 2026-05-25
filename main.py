import numpy as np
import matplotlib.pyplot as plt


def fitness(individual):
    x, y = individual
    eq1 = x ** 2 + y ** 2 - 100
    eq2 = (x - 5) ** 2 + (y - 5) ** 2 - 50
    return -(abs(eq1) + abs(eq2))


# 2. Параметры генетического алгоритма
population_size = 200
n_generations = 100
mutation_rate = 0.1
crossover_rate = 0.8
bounds = [(-15, 15), (-15, 15)]  # x, y

# Инициализация популяции
population = np.random.uniform(
    low=[b[0] for b in bounds],
    high=[b[1] for b in bounds],
    size=(population_size, len(bounds))
)

best_fitness_history = []
best_solution = None
best_fit = -np.inf


# 3. Операторы ГА
def selection(population, fitness_vals):
    selected = []
    for _ in range(len(population)):
        idx = np.random.choice(len(population), size=3, replace=False)
        winner = idx[np.argmax(fitness_vals[idx])]
        selected.append(population[winner])
    return np.array(selected)


def crossover(parent1, parent2):
    if np.random.random() < crossover_rate:
        # Одноточечный кроссовер для двух генов
        point = np.random.randint(1, len(parent1))
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2
    else:
        return parent1.copy(), parent2.copy()


def mutate(individual):
    for i in range(len(individual)):
        if np.random.random() < mutation_rate:
            # Гауссовская мутация
            individual[i] += np.random.normal(0, 1)
            # Ограничиваем границами
            individual[i] = np.clip(individual[i], bounds[i][0], bounds[i][1])
    return individual


# 4. Основной цикл
for gen in range(n_generations):
    # Оценка приспособленности
    fitness_vals = np.array([fitness(ind) for ind in population])

    # Отслеживание лучшего
    current_best_idx = np.argmax(fitness_vals)
    current_best = population[current_best_idx]
    current_best_fitness = fitness_vals[current_best_idx]

    if current_best_fitness > best_fit:
        best_fit = current_best_fitness
        best_solution = current_best.copy()

    best_fitness_history.append(best_fit)

    # Селекция
    selected = selection(population, fitness_vals)

    # Кроссинговер и мутация
    new_population = []
    for i in range(0, population_size, 2):
        parent1 = selected[i]
        parent2 = selected[i + 1] if i + 1 < population_size else selected[0]
        child1, child2 = crossover(parent1, parent2)
        child1 = mutate(child1)
        child2 = mutate(child2)
        new_population.append(child1)
        new_population.append(child2)

    population = np.array(new_population[:population_size])


# 5. Результаты
print(f"Лучшее решение: x = {best_solution[0]:.4f}, y = {best_solution[1]:.4f}")
print(f"Значения уравнений: x^2+y^2 = {best_solution[0] ** 2 + best_solution[1] ** 2:.2f} (должно быть 100)")
print(f"(x-5)^2+(y-5)^2 = {(best_solution[0] - 5) ** 2 + (best_solution[1] - 5) ** 2:.2f} (должно быть 50)")

plt.plot(best_fitness_history)
plt.xlabel('Поколение')
plt.ylabel('Лучшая приспособленность')
plt.title('Сходимость генетического алгоритма')
plt.grid(True)
plt.show()