from collections import Counter
def wl_refine(adj, colors):
    # TODO: signature = (colors[i], sorted neighbour colours); relabel by sorted signature order
    n=len(adj)
    m=len(colors)
    signatures=[]
    for i in range(n):
               sig=(colors[i],tuple(sorted(colors[j] for j in adj[i]))) 
               signatures.append(sig)
    unique_sigs=sorted(list(set(signatures)))
    sig_to_idx={sig:idx for idx,sig in enumerate(unique_sigs)}
    return [sig_to_idx[sig] for sig in signatures]

def wl_iterate(adj, colors=None):
    # TODO: refine until the number of colours stops growing; return (colors, rounds)
    if colors is None:
        colors=[0]*len(adj)
    
    rounds=0
    current_distinct=len(set(colors))
    while True:
        new_colors=wl_refine(adj,colors)
        new_distinct=len(set(new_colors))
        colors=new_colors
        if new_distinct>current_distinct:
            rounds+=1
            current_distinct=new_distinct
        else:
            break
    return colors,rounds

def color_histogram(colors):

    counts=Counter(colors).values()
    return sorted(counts)

def disjoint_union(adj1, adj2):
    nl=len(adj1)
    new_adj1=[list(neighbours) for neighbours in adj1]
    new_adj2=[[j+nl for j in neighbours] for neighbours in adj2]
    return new_adj1+new_adj2


def wl_test(adj1, adj2):
    # TODO: refine jointly on the disjoint union; True when the colour multisets match
    if len(adj1)!=len(adj2):
        return False
    union_adj=disjoint_union(adj1,adj2)
    final_colors,_=wl_iterate(union_adj)

    colors1=final_colors[:len(adj1)]
    colors2=final_colors[len(adj1):]

    # return color_histogram(colors1)==color_histogram(colors2)
    return Counter(colors1) == Counter(colors2)
