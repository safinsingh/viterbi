import numpy as np

def rand_probability_matrix(rows, cols, alpha):
    return np.random.dirichlet(alpha=np.full(cols, alpha), size=rows)

X_size = 15
num_steps = 20

pi = rand_probability_matrix(1, X_size, alpha=0.2).reshape(-1)
P = rand_probability_matrix(X_size, X_size, alpha=0.1)
Q = rand_probability_matrix(X_size, X_size, alpha=0.05)

log_pi = np.log(pi)
log_P = np.log(P)
log_Q = np.log(Q)

X = np.empty(num_steps, dtype=int)
Y = np.empty(num_steps, dtype=int)
X[0] = np.random.choice(X_size, p=pi)
Y[0] = np.random.choice(X_size, p=Q[X[0]])

for i in range(1, num_steps):
    X[i] = np.random.choice(X_size, p=P[X[i - 1]])
    Y[i] = np.random.choice(X_size, p=Q[X[i]])

dp = np.empty((num_steps, X_size))
for i in range(X_size):
    dp[0][i] = log_pi[i] + log_Q[i, Y[0]]

prev = np.empty((num_steps - 1, X_size), dtype=int)
for i in range(1, num_steps):
    for j in range(X_size):
        best_prev = np.argmax(dp[i - 1] + log_P[:, j].T)
        prev[i - 1][j] = best_prev
        dp[i][j] = dp[i - 1][best_prev] + log_P[best_prev, j] + log_Q[j, Y[i]]

best = np.empty(num_steps, dtype=int)
best[0] = np.argmax(dp[-1])
for i in range(1, num_steps):
    best[i] = prev[-i][best[i - 1]]
best = np.flip(best)

def posterior_logp_path(path):
    return log_pi[path[0]] + log_P[path[:-1], path[1:]].sum() + log_Q[path, Y].sum()

print("original:", X)
print("observed:", Y)
print("best    :", best)

p_original = posterior_logp_path(X)
p_best = posterior_logp_path(best)
gap = p_best - p_original

print("best guess was", "%.2f" % (np.exp(gap) * 100) + "% as likely as original")