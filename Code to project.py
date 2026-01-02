import numpy as np 
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import networkx as nx
    
def nodes_degree(A):
    """
    Function returning the degree of a node.
    
    Parameters
    ==========
    A : Adjacency matrix (assumed symmetric).
    """
    
    degree = np.sum(A, axis=0)
    
    return degree

def path_length(A, i, j):
    """
    Function returning the minimum path length between thwo nodes.
    
    Parameters
    ==========
    A : Adjacency matrix (assumed symmetric).
    i, j : Nodes indices.
    """
    
    Lij = -1
    
    if A[i, j] > 0:
        Lij = 1
    else:
        N = np.size(A[0, :])
        P = np.zeros([N, N]) + A
        n = 1
        running = True
        while running:
            P = np.matmul(P, A)
            n += 1
            running
            if P[i, j] > 0:
                Lij = n           
            if (n > N) or (Lij > 0):
                running = False   
    
    return Lij

def matrix_path_length(A):
    """
    Function returning a matrix L of minimum path length between nodes.
    
    Parameters
    ==========
    A : Adjacency matrix (assumed symmetric).
    """
    
    N = np.size(A[0, :])
    L = np.zeros([N, N]) - 1 
    
    for i in range(N):
        for j in range(i + 1, N):
            L[i, j] = path_length(A, i, j)
            L[j, i] = L[i, j]
    
    return L

def clustering_coefficient(A, system = "Whole system", NBrain = 60):
    ### clustering coefficient global, brain, gut. Brain-gut funkar inte.
    """
    Function returning the clustering coefficient of a graph.
    
    Parameters
    ==========
    A : Adjacency matrix (assumed symmetric).
    """
    if system == "Whole system":        
        K = nodes_degree(A)

        C_n = np.sum(np.diagonal(np.linalg.matrix_power(A, 3)))
        C_d = np.sum(K * (K - 1))
        
        C = C_n / C_d
        
        return C
    if system == "Brain":
        K = nodes_degree(A[:NBrain,:NBrain])

        C_n = np.sum(np.diagonal(np.linalg.matrix_power(A[:NBrain,:NBrain], 3)))
        C_d = np.sum(K * (K - 1))
        
        C = C_n / C_d
        
        return C
    if system == "Gut":
        K = nodes_degree(A[NBrain:,NBrain:])

        C_n = np.sum(np.diagonal(np.linalg.matrix_power(A[NBrain:,NBrain:], 3)))
        C_d = np.sum(K * (K - 1))
        
        C = C_n / C_d
        
        return C
    else:
        raise ValueError("Wrong system name was specified")
    
def fiedler_value(A, tol=1e-12):
    """
    Computes the Fiedler value (second-smallest Laplacian eigenvalue)
    safely for symmetric, sparse, or disconnected graphs.
    
    Parameters
    ==========
    A : adjacency matrix (NxN)
    tol : small threshold to treat tiny negatives as zero
    """
    # Compute Laplacian
    D = np.diag(nodes_degree(A))
    L = D - A
    
    # Compute eigenvalues
    eigvals = np.linalg.eigvalsh(L)
    
    # Set very small negatives to zero
    #eigvals[eigvals < tol] = 0
    
    # Second-smallest eigenvalue = Fiedler
    fiedler = eigvals[1]
    largest = eigvals[-1]
    ratio = fiedler / largest
    
    return fiedler, largest, ratio

def global_efficiency(L, system="Whole system", NBrain = 60, NGut = 20):
    #Whole system
    L = L.copy().astype(float)
    N = L.shape[0]
    if NBrain+NGut != N:
        raise ValueError("Wrong NBrain and NGut values")

    L[L < 1] = np.inf
    #np.fill_diagonal(L, np.inf)

    invL = 1 / L
    #invL[np.isinf(invL)] = 0
    if system == "Whole system":
        return np.sum(invL) / (N * (N - 1))
    if system == "Brain":
        return np.sum(invL[:NBrain,:NBrain]) / (NBrain * (NBrain - 1))
    if system == "Gut":
        return np.sum(invL[NBrain:,NBrain:]) / (NGut * (NGut - 1))
    if system == "Brain-Gut":
        return (np.sum(invL[NBrain:,:NBrain])+np.sum(invL[:NBrain,NBrain:])) / (2*NBrain*NGut)
    else:
        raise ValueError("Wrong system name was specified")



def no_path_matrix(L):
    """
    Function returning a matrix of nodes with no path length, excluding self pathing nodes (nodes that have their own edges connected to them).
    
    Parameters
    ==========
    L : Path length matrix.
    """
    zeros = np.where(L==-1)
    No_path = np.zeros_like(L)
    for i, j in zip(*zeros):
        if i != j:
            No_path[i, j] = -1
    return No_path, np.where(No_path==-1)

def watts_strogatz_sw(n, c, p, Random = True, seed = 0):
    """
    Function generating a Watts-Strogatz small-world model
    
    Parameters
    ==========
    n : Number of nodes.
    c : Number of connected nearest neigbours. Must be even.
    p : Probability that each existing edge is randomly rewired.
    Random : True creates random connections while False chooses from a fix seed.
    seed : sets the seed if Random is False.
    """
    A = np.zeros([n, n])
    A_rewired = np.zeros([n, n])
    if Random: 
        P = np.random.rand(n, n)    
    else:
        np.random.seed(seed)    
        P = np.random.rand(n, n)    
        

    
    c_half = int(c / 2)
    
    for i in range(n):
        for j in range(i + 1, i + 1 + c_half):
            A[i, j % n] = 1
            A[j % n, i] = 1

            
    for i in range(n):
        for j in range(i + 1, i + 1 + c_half):
            if P[i, j % n] < p:
                # Select a random node.
                if Random:
                    k = (np.random.randint(n - 1) + 1) + i
                else:
                    np.random.seed(seed)
                    k = (np.random.randint(n - 1) + 1) + i
                A_rewired[i, k % n] = 1
                A_rewired[k % n, i] = 1
            else:
                A_rewired[i, j % n] = 1
                A_rewired[j % n, i] = 1

    # This below is for plotting in a circular arrangement.
    x = np.cos(np.arange(n) / n * 2 * np.pi)
    y = np.sin(np.arange(n) / n * 2 * np.pi) 
    
    return A_rewired, x, y

def erdos_renyi_rg(n, p, Random = True, seed = 0, directed = False):
    """
    Function generating an Erdős-Rényi random graph
    
    Parameters
    ==========
    n : Number of nodes.
    p : Probability that each possible edge is present.
    Random : True creates random connections while False chooses from a fix seed.
    seed : sets the seed if Random is False.
    directed : Makes matrix symmetrical
    """
    A = np.zeros([n, n])
    if Random: 
        rn = np.random.rand(n, n)
    else:
        np.random.seed(seed)
        rn = np.random.rand(n, n)
    if directed:
        A[np.where(rn < p)] = 1
        
        for i in range(n):
            A[i, i] = 0
    else:
        A[rn < p] = 1

        # Remove self-loops
        np.fill_diagonal(A, 0)

        # Make undirected: mirror the upper triangle to the lower triangle
        A = np.triu(A)  # keep only upper triangle
        A = A + A.T     # reflect it to lower triangle

        # Remove self-loops
        np.fill_diagonal(A, 0)

        # Make undirected: mirror the upper triangle to the lower triangle
        A = np.triu(A)  # keep only upper triangle
        A = A + A.T    
        
    # This below is for plotting in a circular arrangement.
    x = np.cos(np.arange(n) / n * 2 * np.pi)
    y = np.sin(np.arange(n) / n * 2 * np.pi) 
    
    return A, x, y

def albert_barabasi_pg(n0, m, n, Random=False, seed = 0):
    """
    Function generating an Albert-Barabási preferential-growth model
    
    Parameters
    ==========
    n0 : Initial number of nodes.
    m : Number of connections
    n : Final number of nodes.
    """
    
    A = np.zeros([n, n]) 
    A[0:n0, 0:n0] = 1  # Fully connect the initial nodes.
    for i in range(n0):
        A[i, i] = 0
    
    for i in range(n - n0):
        K = nodes_degree(A[0:n0 + i, 0:n0 + i])
        D = K / np.sum(K)
        if not Random:
            np.random.seed(seed)
        new_connections = np.random.choice(
            np.arange(n0 + i), m ,replace=False, p=D)
        for j in new_connections:
            A[n0 + i, j] = 1
            A[j, n0 + i] = 1
        
    # This below is for plotting in a circular arrangement.
    x = np.cos(np.arange(n) / n * 2 * np.pi)
    y = np.sin(np.arange(n) / n * 2 * np.pi) 
    
    return A, x, y

def brain_gut_system(A, B, p, Random = True, directed = True, seed=0):
    """
    Function generating a conjoint system
    
    Parameters
    ==========
    A : brain
    B : gut
    p : Probability to connect a node from brain to gut
    Random : True creates random connections while False chooses from a fix seed.
    directed: determines whether the brain guts connections are directed (True) or undirected (False)
    seed : sets the seed if Random is False.
    """
    NA = np.size(A[0, :])
    NB = np.size(B[0, :])
    Nsystem = NA+NB
    Brain_gut = np.zeros([Nsystem, Nsystem])
    if Random:
        P = np.random.rand(Nsystem, Nsystem)
    else:
        np.random.seed(seed)    
        P = np.random.rand(Nsystem, Nsystem)
    if directed:
        Brain_gut[np.where(P < p)] = 1
    
        for i in range(Nsystem):
            Brain_gut[i, i] = 0
    else:
        for i in range(Nsystem):
            for j in range(i,Nsystem):
                    if P[i,j]<p:
                        Brain_gut[i, j] = 1
                        Brain_gut[j, i] = 1
        for i in range(Nsystem):
            Brain_gut[i, i] = 0
    Brain_gut[0:NA,0:NA] = A
    Brain_gut[NA:,NA:]= B

    # This below is for plotting in a circular arrangement.
    # x = np.cos(np.arange(Nsystem) / Nsystem * 2 * np.pi)
    # y = np.sin(np.arange(Nsystem) / Nsystem * 2 * np.pi) 


    # This replaces the circular layout you currently have
    # Brain in Quadrant II, Gut in Quadrant IV

    # 1. Generate circular layouts separately
    xA = 1.5*np.cos(np.linspace(0, 2*np.pi, NA, endpoint=False))
    yA = 1.5*np.sin(np.linspace(0, 2*np.pi, NA, endpoint=False))

    xB = 1.5*np.cos(np.linspace(0, 2*np.pi, NB, endpoint=False))
    yB = 1.5*np.sin(np.linspace(0, 2*np.pi, NB, endpoint=False))

    # 2. Move brain to Q2: (x < 0, y > 0)
    xA = -0.6 + 0.3 * xA
    yA = +0.6 + 0.3 * yA

    # 3. Move gut to Q4: (x > 0, y < 0)
    xB = +0.6 + 0.3 * xB
    yB = -0.6 + 0.3 * yB

    # 4. Combine into one coordinate list
    x = np.concatenate([xA, xB])
    y = np.concatenate([yA, yB])
    return Brain_gut, x, y

def remove_nodes(A, n_remove=None, p=None, nodes_remove=None, Random = True, choose = False, x = False, y = False, seed=None):
    """
    Function deleting nodes of a matrix
    
    Parameters
    ==========
    A : Matrix with nodes.
    n_remove : number of nodes to remove. Deletes random nodes (if choose = False and if random = False).
    p : Probability to remove nodes (if choose = False).
    nodes_remove : a list of nodes to remove (if choose = True) ([node1=3,node2=6...]).
    Random : True removes random nodes with probability p while False removes n_remove nodes (if choose = False).
    choose : determines whether we choose which nodes to remove (True) or if random (False)
    x and y : The coordinates to plot the old matrix with nodes.

    """
    A_new = A.copy()
    if choose:
        if nodes_remove is None:
                raise ValueError("nodes_remove must be specified when choose=True.")
        remove = np.sort(nodes_remove)
        A_new = np.delete(A_new, remove, axis=0)
        A_new = np.delete(A_new, remove, axis=1)
    else:
        N = np.size(A[0, :])
        remove = []
        if Random:
            if p is None:
                raise ValueError("p must be specified when Random=True.")
            P = np.random.rand(N)
            for i in range(N):
                if P[i]<p:
                    remove.append(i) #i represents node i
            if len(remove)==0:
                raise ValueError("No nodes were removed")
            else:
                remove = np.sort(remove)  
                A_new = np.delete(A_new, remove, axis=0)
                A_new = np.delete(A_new, remove, axis=1)
        else:
            if n_remove is None:
                raise ValueError("n_remove must be specified when Random=False.")
            if seed is not None:
                np.random.seed(seed)
            remove = np.random.choice(N, size=int(n_remove), replace=False)
            remove = np.sort(remove)
            A_new = np.delete(A_new, remove, axis=0)
            A_new = np.delete(A_new, remove, axis=1)

    x_new, y_new = None, None
    if x is not False and y is not False:
        x_new = np.delete(x, remove)
        y_new = np.delete(y, remove)
    return A_new, x_new, y_new

def remove_edge(A, e_remove=None, p=None, edges_remove=None, Random = True, choose = False, directed = True, seed = None):
    """
    Function deleting edges between nodes of a matrix
    
    Parameters
    ==========
    A : Matrix with nodes.
    e_remove : number of edges to remove. Deletes random edges (if choose = False and if random = False).
    p : Probability to remove edges (if choose = False).
    edges_remove : a list of edges to remove (if choose = True) (specify elements in matrix [(2,3),(1,3)...]).
    Random : True removes random edges with probability p while False removes e_remove nodes (if choose = False).
    choose : determines whether we choose which edges to remove (True) or if random (False)
    directed : Determines whether directed or undirected graph. If False removes pair of symmetrical edges.

    """
    A_new = A.copy()
    if choose:
        if edges_remove is None:
                raise ValueError("edges_remove must be specified when choose=True.")
        if directed:
            for n1, n2 in edges_remove:
                A_new[n1,n2]=0
        else:
            for n1, n2 in edges_remove:
                A_new[n1,n2]=0
                A_new[n2,n1]=0
    else:
        N = np.size(A[0, :])
        if Random:
            if p is None:
                raise ValueError("p must be specified when Random=True.")
            P = np.random.rand(N, N)
            if directed:
                for i in range(N):
                    for j in range(N):
                        if A_new[i, j] == 1 and P[i, j] < p:
                            A_new[i,j]=0
                if np.array_equal(A_new, A):
                    raise ValueError("No edges were removed")
            else:
                for i in range(N):
                    for j in range(i+1,N):
                        if P[i,j]<p:
                            A_new[i,j]=0
                            A_new[j,i]=0
                if np.array_equal(A_new, A):
                    raise ValueError("No edges were removed")
        else:
            if e_remove is None:
                    raise ValueError("e_remove must be specified when Random=False.")
            if directed:
                if e_remove > np.sum(A == 1):
                    raise ValueError("Not enough edges to remove.")
                edges = np.argwhere(A >= 1)

                # Randomly choose 10 unique indices
                if seed is not None:
                    np.random.seed(seed)
                to_remove = edges[np.random.choice(len(edges), int(e_remove), replace=False)]

                # Set those positions to 0
                for i, j in to_remove:
                    A_new[i, j] = 0
            else:
                if e_remove > np.sum(np.triu(A, 1) == 1):
                    raise ValueError("Not enough edges to remove.")
                edges = np.argwhere(np.triu(A, 1) == 1)

                # Randomly choose 10 unique indices
                if seed is not None:
                    np.random.seed(seed)
                to_remove = edges[np.random.choice(len(edges), int(e_remove), replace=False)]
                print(to_remove,"Edges to remove")

                # Set those positions to 0
                for i, j in to_remove:
                    A_new[i, j] = 0
                    A_new[j, i] = 0
    return A_new

def neuron_clusters(A, threshold=1e-6):
    """
    Function returning the components of a network and their sizes
    
    Parameters
    ==========
    A : Matrix with nodes.
    threshold : Puts a threshold on the "weights" of the edges. Not important since we only have 0 and 1.

    """
    # Build adjacency: two neurons are connected if they share any connection
    # through weights above threshold.
    N_clusters = (np.abs(A) > threshold).astype(int)
    
    # Convert to undirected
    N_clusters = np.maximum(N_clusters, N_clusters.T)
    np.fill_diagonal(N_clusters, 0)

    # Build graph and find components
    G = nx.from_numpy_array(N_clusters)
    components = list(nx.connected_components(G))
    
    sizes = [len(c) for c in components]
    return components, sizes    

def highest_betweenness_edges(A, n_remove=10):
    """
    Function returning the highest betweenness edges
    
    Parameters
    ==========
    A : Matrix with nodes.
    n_remove : number of edges to remove

    """
    # Convert adjacency matrix to NetworkX graph
    G = nx.from_numpy_array(A)
    
    # Compute edge betweenness centrality
    edge_bc = nx.edge_betweenness_centrality(G)
    
    # Sort edges by descending betweenness
    edges_sorted = sorted(edge_bc.items(), key=lambda x: -x[1])
    
    # Take top n_remove edges
    edges_to_remove = [edge for edge, _ in edges_sorted[:n_remove]]
    
    return edges_to_remove

##################################################          ##################################################
#                                                 Simulation                                                 #
##################################################          ##################################################

################################# Main network WS #################################
print("Main network WS")
nBrain = 60
p = 0.2
c = 8

A_WSBrain, x_WSBrain, y_WSBrain = watts_strogatz_sw(nBrain, c, p, Random = False, seed = 0)

nGut = 20
p = 0.1
c = 2 #c=4 med p=0.4 funkar också men lite konstiga resultat. c=4 e också orealistiskt när nGut = 20

A_WSGut, x_WSGut, y_WSGut = watts_strogatz_sw(nGut, c, p, Random = False, seed = 4)
p = 0.05

A_WS_BrainGut, x_WSBrainGut, y_WSBrainGut = brain_gut_system(A_WSBrain, A_WSGut, p, Random = False, directed = False, seed=2)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
NBrainGut = np.size(A_WS_BrainGut[0, :])

for i in range(NBrainGut):
    for j in range(NBrainGut):
        if A_WS_BrainGut[i, j] > 0:
            ax.plot([x_WSBrainGut[i], x_WSBrainGut[j]], [y_WSBrainGut[i], y_WSBrainGut[j]], '-', 
                     color='k')
            
brain_mask = x_WSBrainGut < 0
gut_mask   = x_WSBrainGut > 0

ax.plot(x_WSBrainGut[brain_mask], y_WSBrainGut[brain_mask],
         'o', color='tab:blue', markersize=8, label='Brain')

ax.plot(x_WSBrainGut[gut_mask], y_WSBrainGut[gut_mask],
         'o', color='tab:orange', markersize=8, label='Gut')
      
ax.set_title(f'Brain–Gut network (N = {NBrainGut})', fontsize=20)
ax.set_aspect('equal')
ax.legend(fontsize=20)


ax = axes[1]

im = ax.imshow(A_WS_BrainGut, cmap='inferno', vmin=0, vmax=1)
ax.set_title('Brain–Gut adjacency matrix', fontsize=20)

# Colorbar (linked to second axis)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()

L = matrix_path_length(A_WS_BrainGut)
# plt.figure(figsize=(6, 6))
# plt.imshow(L, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()


print(fiedler_value(A_WS_BrainGut), "fiedler value")
print()
print(global_efficiency(L, system = "Whole system"), "global efficiency whole system")
print(global_efficiency(L, system = "Brain"), "global efficiency Brain")
print(global_efficiency(L, system = "Gut"), "global efficiency Gut")
print(global_efficiency(L, system = "Brain-Gut"), "global efficiency Brain-Gut")
print()
print(clustering_coefficient(A_WS_BrainGut, system="Whole system"), "clustering coefficient whole system")
print(clustering_coefficient(A_WS_BrainGut, system="Brain"), "clustering coefficient Brain")
print(clustering_coefficient(A_WS_BrainGut, system="Gut"), "clustering coefficient Gut")
print()
#print(np.where(L==-1))
#print(nodes_degree(A_WS_BrainGut), "node degree")

# no_path, no_path_nodes = no_path_matrix(L)
# plt.figure(figsize=(6, 6))
# plt.imshow(no_path, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()
# #print(no_path_nodes, "no_path_nodes")
clusters, sizes = neuron_clusters(A_WS_BrainGut)
print(clusters, "Clusters", sizes,"Cluster sizes")
print()
print()

################################# Network 2: remove 20 highest degree nodes #################################
print("Removing specific nodes")
degree = nodes_degree(A_WS_BrainGut)
nodes_to_remove = np.argsort(-degree)[:20]
print(nodes_to_remove, "Nodes to remove")
print()
A_WS_remove10N, x_remove10N, y_remove10N = remove_nodes(A_WS_BrainGut, n_remove=None, p=None, nodes_remove=nodes_to_remove, Random = False, choose = True, x = x_WSBrainGut, y = y_WSBrainGut)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
NBrainGutN = np.size(A_WS_remove10N[0, :])

for i in range(NBrainGutN):
    for j in range(NBrainGutN):
        if A_WS_remove10N[i, j] > 0:
            ax.plot([x_remove10N[i], x_remove10N[j]], [y_remove10N[i], y_remove10N[j]], '-', 
                     color='k')
            
brain_mask = x_remove10N < 0
gut_mask   = x_remove10N > 0
ax.plot(x_remove10N[brain_mask], y_remove10N[brain_mask],
         'o', color='tab:blue', markersize=8, label='Brain')

ax.plot(x_remove10N[gut_mask], y_remove10N[gut_mask],
         'o', color='tab:orange', markersize=8, label='Gut')

ax.set_title(f'Brain–Gut network (N = {NBrainGutN})', fontsize=20)
ax.set_aspect('equal')
ax.legend(fontsize=20)

ax = axes[1]
im = ax.imshow(A_WS_remove10N, cmap='inferno', vmin=0, vmax=1)
ax.set_title('Brain–Gut adjacency matrix', fontsize=20)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

L = matrix_path_length(A_WS_remove10N)
# plt.figure(figsize=(6, 6))
# plt.imshow(L, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()


print(fiedler_value(A_WS_remove10N), "fiedler value")
print()
NBrain = nBrain
NGut= nGut
for i in nodes_to_remove:
    if i<nBrain:
        NBrain -=1
    else:
        NGut -=1
print(global_efficiency(L, system = "Whole system", NBrain=NBrain, NGut=NGut), "global efficiency whole system")
print(global_efficiency(L, system = "Brain", NBrain=NBrain, NGut=NGut), "global efficiency Brain")
print(global_efficiency(L, system = "Gut", NBrain=NBrain, NGut=NGut), "global efficiency Gut")
print(global_efficiency(L, system = "Brain-Gut", NBrain=NBrain, NGut=NGut), "global efficiency Brain-Gut")
print()
print(clustering_coefficient(A_WS_remove10N, system = "Whole system", NBrain = NBrain), "clustering coefficient whole system")
print(clustering_coefficient(A_WS_remove10N, system = "Brain", NBrain = NBrain), "clustering coefficient Brain")
print(clustering_coefficient(A_WS_remove10N, system = "Gut", NBrain = NBrain), "clustering coefficient Gut")
print()
#print(np.where(L==-1))
#print(nodes_degree(A_WS_remove10N), "node degree")

# no_path, no_path_nodes = no_path_matrix(L)
# plt.figure(figsize=(6, 6))
# plt.imshow(no_path, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()
# #print(no_path_nodes, "no_path_nodes")
clusters, sizes = neuron_clusters(A_WS_remove10N)
print(clusters, "Clusters", sizes,"Cluster sizes")
print()
print()

################################# Network 3: remove 40 edges with highest “betweenness centrality” #################################
print("Removing specific edges")

edges_to_remove = highest_betweenness_edges(A_WS_BrainGut, n_remove=int(40))
print(edges_to_remove, "edges to remove")
print()
A_WS_remove10e = remove_edge(A_WS_BrainGut, e_remove=None, p=None, edges_remove=edges_to_remove, Random = False, choose = True, directed = False)
x_remove10e = x_WSBrainGut.copy()
y_remove10e = y_WSBrainGut.copy()

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
NBrainGut = np.size(A_WS_remove10e[0, :])

for i in range(NBrainGut):
    for j in range(NBrainGut):
        if A_WS_remove10e[i, j] > 0:
            ax.plot([x_remove10e[i], x_remove10e[j]], [y_remove10e[i], y_remove10e[j]], '-', 
                     color='k')
            
brain_mask = x_remove10e < 0
gut_mask   = x_remove10e > 0
ax.plot(x_remove10e[brain_mask], y_remove10e[brain_mask],
         'o', color='tab:blue', markersize=8, label='Brain')

ax.plot(x_remove10e[gut_mask], y_remove10e[gut_mask],
         'o', color='tab:orange', markersize=8, label='Gut')
      
ax.set_title(f'Brain–Gut network (N = {NBrainGut})', fontsize=20)
ax.set_aspect('equal')
ax.legend(fontsize=20)


ax = axes[1]
im = ax.imshow(A_WS_remove10e, cmap='inferno', vmin=0, vmax=1)
ax.set_title('Brain–Gut adjacency matrix', fontsize=20)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.title("Brain–Gut adjacency matrix")
plt.show()

L = matrix_path_length(A_WS_remove10e)
# plt.figure(figsize=(6, 6))
# plt.imshow(L, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()


print(fiedler_value(A_WS_remove10e), "fiedler value")
print()
print(global_efficiency(L, system = "Whole system"), "global efficiency whole system")
print(global_efficiency(L, system = "Brain"), "global efficiency Brain")
print(global_efficiency(L, system = "Gut"), "global efficiency Gut")
print(global_efficiency(L, system = "Brain-Gut"), "global efficiency Brain-Gut")
print()
print(clustering_coefficient(A_WS_remove10e, system="Whole system"), "clustering coefficient whole system")
print(clustering_coefficient(A_WS_remove10e, system="Brain"), "clustering coefficient Brain")
print(clustering_coefficient(A_WS_remove10e, system="Gut"), "clustering coefficient Gut")
print()
#print(np.where(L==-1))
#print(nodes_degree(A_WS_remove10e), "node degree")

# no_path, no_path_nodes = no_path_matrix(L)
# plt.figure(figsize=(6, 6))
# plt.imshow(no_path, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()
# #print(no_path_nodes, "no_path_nodes")
clusters, sizes = neuron_clusters(A_WS_remove10e)
print(clusters, "Clusters", sizes,"Cluster sizes")
print()
print()

################################# Network 4: remove 20 random nodes #################################
print("Removing random nodes")
np.random.seed(10)
nodes_to_remove = np.random.choice(80, size=20, replace=False)
print(nodes_to_remove, "Nodes to remove")
print()
A_WS_randomremove10N, x_randomremove10N, y_randomremove10N = remove_nodes(A_WS_BrainGut, n_remove=None, p=None, nodes_remove=nodes_to_remove, Random = False, choose = True, x = x_WSBrainGut, y = y_WSBrainGut)


fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
NBrainGutN = np.size(A_WS_randomremove10N[0, :])

for i in range(NBrainGutN):
    for j in range(NBrainGutN):
        if A_WS_randomremove10N[i, j] > 0:
            ax.plot([x_randomremove10N[i], x_randomremove10N[j]], [y_randomremove10N[i], y_randomremove10N[j]], '-', 
                     color='k')
            
brain_mask = x_randomremove10N < 0
gut_mask   = x_randomremove10N > 0
ax.plot(x_randomremove10N[brain_mask], y_randomremove10N[brain_mask],
         'o', color='tab:blue', markersize=8, label='Brain')

ax.plot(x_randomremove10N[gut_mask], y_randomremove10N[gut_mask],
         'o', color='tab:orange', markersize=8, label='Gut')
      
ax.set_title(f'Brain–Gut network (N = {NBrainGutN})', fontsize=20)
ax.set_aspect('equal')
ax.legend(fontsize=20)


ax = axes[1]
im = ax.imshow(A_WS_randomremove10N, cmap='inferno', vmin=0, vmax=1)
ax.set_title('Brain–Gut adjacency matrix', fontsize=20)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.title("Brain–Gut adjacency matrix")
plt.show()

L = matrix_path_length(A_WS_randomremove10N)
# plt.figure(figsize=(6, 6))
# plt.imshow(L, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()


print(fiedler_value(A_WS_randomremove10N), "fiedler value")
print()
NBrain = nBrain
NGut= nGut
for i in nodes_to_remove:
    if i<nBrain:
        NBrain -=1
    else:
        NGut -=1
print(global_efficiency(L, system = "Whole system", NBrain=NBrain, NGut=NGut), "global efficiency whole system")
print(global_efficiency(L, system = "Brain", NBrain=NBrain, NGut=NGut), "global efficiency Brain")
print(global_efficiency(L, system = "Gut", NBrain=NBrain, NGut=NGut), "global efficiency Gut")
print(global_efficiency(L, system = "Brain-Gut", NBrain=NBrain, NGut=NGut), "global efficiency Brain-Gut")
print()
print(clustering_coefficient(A_WS_randomremove10N, system = "Whole system", NBrain = NBrain), "clustering coefficient whole system")
print(clustering_coefficient(A_WS_randomremove10N, system = "Brain", NBrain = NBrain), "clustering coefficient Brain")
print(clustering_coefficient(A_WS_randomremove10N, system = "Gut", NBrain = NBrain), "clustering coefficient Gut")
print()
#print(np.where(L==-1))
#print(nodes_degree(A_WS_remove10N), "node degree")

# no_path, no_path_nodes = no_path_matrix(L)
# plt.figure(figsize=(6, 6))
# plt.imshow(no_path, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()
# #print(no_path_nodes, "no_path_nodes")
clusters, sizes = neuron_clusters(A_WS_randomremove10N)
print(clusters, "Clusters", sizes,"Cluster sizes")
print()
print()

################################# Network 5: remove 40 edges with highest “betweenness centrality” #################################
print("Removing random edges")
A_WS_randomremove10e = remove_edge(A_WS_BrainGut, e_remove=40, p=None, edges_remove=None, Random = False, choose = False, directed = False, seed = 11)
x_randomremove10e = x_WSBrainGut.copy()
y_randomremove10e = y_WSBrainGut.copy()

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax = axes[0]
NBrainGut = np.size(A_WS_randomremove10e[0, :])

for i in range(NBrainGut):
    for j in range(NBrainGut):
        if A_WS_randomremove10e[i, j] > 0:
            ax.plot([x_randomremove10e[i], x_randomremove10e[j]], [y_randomremove10e[i], y_randomremove10e[j]], '-', 
                     color='k')
            
brain_mask = x_randomremove10e < 0
gut_mask   = x_randomremove10e > 0
ax.plot(x_randomremove10e[brain_mask], y_randomremove10e[brain_mask],
         'o', color='tab:blue', markersize=8, label='Brain')

ax.plot(x_randomremove10e[gut_mask], y_randomremove10e[gut_mask],
         'o', color='tab:orange', markersize=8, label='Gut')
      
ax.set_title(f'Brain–Gut network (N = {NBrainGut})', fontsize=20)
ax.set_aspect('equal')
ax.legend(fontsize=20)

ax = axes[1]
im = ax.imshow(A_WS_randomremove10e, cmap='inferno', vmin=0, vmax=1)
ax.set_title('Brain–Gut adjacency matrix', fontsize=20)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.title("Brain–Gut adjacency matrix")
plt.show()

L = matrix_path_length(A_WS_randomremove10e)
# plt.figure(figsize=(6, 6))
# plt.imshow(L, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()


print(fiedler_value(A_WS_randomremove10e), "fiedler value")
print()
print(global_efficiency(L, system = "Whole system"), "global efficiency whole system")
print(global_efficiency(L, system = "Brain"), "global efficiency Brain")
print(global_efficiency(L, system = "Gut"), "global efficiency Gut")
print(global_efficiency(L, system = "Brain-Gut"), "global efficiency Brain-Gut")
print()
print(clustering_coefficient(A_WS_randomremove10e, system="Whole system"), "clustering coefficient whole system")
print(clustering_coefficient(A_WS_randomremove10e, system="Brain"), "clustering coefficient Brain")
print(clustering_coefficient(A_WS_randomremove10e, system="Gut"), "clustering coefficient Gut")
print()
#print(np.where(L==-1))
#print(nodes_degree(A_WS_randomremove10e), "node degree")

# no_path, no_path_nodes = no_path_matrix(L)
# plt.figure(figsize=(6, 6))
# plt.imshow(no_path, cmap='inferno')
# plt.colorbar()
# plt.title("Brain–Gut adjacency matrix")
# plt.show()
# #print(no_path_nodes, "no_path_nodes")
clusters, sizes = neuron_clusters(A_WS_randomremove10e)
print(clusters, "Clusters", sizes,"Cluster sizes")
