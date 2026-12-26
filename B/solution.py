N = int(input())
d =list(map(int, input().split()))
a = input().split()
p= list(map(int,input().split()))

st = N * [1]
for i in range(N -2, -1,-1):
    st[i] = st[i+1] * d[i+1]

inds =[0]
for axs in p:
    i = axs - 1
    if d[i] > 1:
        new_inds = []
        for j in inds:
            for x in range(d[i]):
                new_inds.append(j + x * st[i])
        inds = new_inds
print(" ".join(a[i] for i in inds))