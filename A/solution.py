K = int(input())
C =list(map(int, input().split()))

a = [(x / (sum(C) - x))**0.5 for x in C]
for i in range(K):
    row =[]
    for z in range(K):
        if i == z:
            row.append("1")
        else:
            row.append(f"{ -a[i] * a[z]:.10f}")
    print(" ".join(row))