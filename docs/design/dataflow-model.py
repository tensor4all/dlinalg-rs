# Exhaustive search over schedules of small random programs, checking for stuck states.
import random,sys,time
def gen(rng,R,C,N,full):
    ops=[]
    for i in range(N):
        k=rng.choice(['c','c','m','g']); r=rng.randrange(R) if k=='c' else None
        on=[r] if k=='c' else list(range(R))
        deps={q:[j for j in range(i) if q in ops[j]['on'] and rng.random()<.3] for q in on}
        ops.append(dict(k=k,on=on,deps=deps,ch=rng.randrange(2)))
        w=[]
        for q in range(R):
            m=max(1,C-1); w.append(C if full and rng.random()<.5 else rng.randint(1,m))
        ops[-1]['w']=w
    return ops
def stuck(ops,R,C,free=True,order=True,poll=True):
    N=len(ops); start=tuple([0]*(R*N)); seen={start}; st=[start]
    while st:
        s=st.pop(); g=lambda r,i:s[r*N+i]; nxt=[]
        for r in range(R):
            mine=[i for i in range(N) if r in ops[i]['on']]
            used=sum((1 if ops[i]['k']=='c' else ops[i]['w'][r]) for i in mine if g(r,i)==1 and ops[i]['k']!='m')
            gang=any(g(r,i)==1 and ops[i]['k']=='g' for i in mine)
            for i in mine:
                o=ops[i]
                if g(r,i)==1 and o['k']=='c': nxt.append([(r,i,2)])
                if g(r,i) or any(g(r,j)!=2 for j in o['deps'][r]): continue
                if o['k']=='c':
                    if used<C: nxt.append([(r,i,1)])
                elif o['k']=='m':
                    if any(ops[j]['k']=='m' and ops[j]['ch']==o['ch'] and g(r,j)==0 for j in mine if j<i): continue
                    if not poll and gang: continue
                    nxt.append([(r,i,1)])
                else:
                    if gang or used+o['w'][r]>C: continue
                    if order and any(ops[j]['k']=='g' and g(r,j)!=2 for j in mine if j<i): continue
                    if free and o['w'][r]==C and any(g(r,j)!=2 for j in mine if j<i): continue
                    nxt.append([(r,i,1)])
        for i in range(N):
            if ops[i]['k']!='c' and all(g(r,i)==1 for r in range(R)): nxt.append([(r,i,2) for r in range(R)])
        if not nxt and any(g(r,i)!=2 for i in range(N) for r in ops[i]['on']): return s
        for m in nxt:
            t=list(s)
            for r,i,v in m: t[r*N+i]=v
            t=tuple(t)
            if t not in seen: seen.add(t); st.append(t)
    return None
rng=random.Random(1)
for name,kw in [('all rules',{}),('no free worker',dict(free=False)),('gangs unordered',dict(order=False)),('coordinator blocks in gang',dict(poll=False))]:
    rng=random.Random(1); t=time.time(); n=bad=0
    while time.time()-t<11:
        R=rng.choice([2,2,3]);C=rng.choice([1,2,3]);N=rng.randint(3,7 if R==2 else 5)
        n+=1; bad+=stuck(gen(rng,R,C,N,True),R,C,**kw) is not None
    print(f'{name:28s} programs {n:6d} stuck {bad}',flush=True)
