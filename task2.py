import sys
from collections import defaultdict, deque
from pyspark import SparkContext


def build_graph(sc, input_file_path, filter_threshold):
    raw = sc.textFile(input_file_path)
    header = raw.first()


    user_business = (
        raw.filter(lambda line: line != header)
           .map(lambda line: line.strip().split(","))
           .map(lambda x: (x[1], x[0]))
           .cache()
    )


    user_pairs = (
        user_business.join(user_business)
        .map(lambda x: x[1])                         
        .filter(lambda x: x[0] < x[1])              
        .map(lambda x: (x, 1))
        .reduceByKey(lambda a, b: a + b)
        .filter(lambda x: x[1] >= filter_threshold)
        .map(lambda x: x[0])
        .cache()
    )


    edges = user_pairs.collect()

    adjacency = defaultdict(set)
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)


    adjacency = dict(adjacency)

    return adjacency


def compute_edge_betweenness(adjacency):
    betweenness = defaultdict(float)
    nodes = list(adjacency.keys())

    for root in nodes:

        parents = defaultdict(list)
        levels = {root: 0}
        num_paths = defaultdict(float)
        num_paths[root] = 1.0
        traversal_order = []

        queue = deque([root])


        while queue:
            node = queue.popleft()
            traversal_order.append(node)

            for nbr in adjacency[node]:
                if nbr not in levels:
                    levels[nbr] = levels[node] + 1
                    queue.append(nbr)

                if levels[nbr] == levels[node] + 1:
                    parents[nbr].append(node)
                    num_paths[nbr] += num_paths[node]


        node_credit = dict((node, 1.0) for node in traversal_order)

        for node in reversed(traversal_order):
            for parent in parents[node]:
                contribution = (num_paths[parent] / num_paths[node]) * node_credit[node]
                edge = tuple(sorted((parent, node)))
                betweenness[edge] += contribution
                node_credit[parent] += contribution


    for edge in betweenness:
        betweenness[edge] /= 2.0

    return dict(betweenness)


def connected_components(adjacency):
    visited = set()
    communities = []

    for node in adjacency.keys():
        if node in visited:
            continue

        community = []
        queue = deque([node])
        visited.add(node)

        while queue:
            cur = queue.popleft()
            community.append(cur)

            for nbr in adjacency[cur]:
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)

        communities.append(sorted(community))

    return communities


def compute_modularity(communities, current_adj, original_adj, m):

    original_degree = dict((node, len(neighbors)) for node, neighbors in original_adj.items())

    modularity = 0.0
    two_m = 2.0 * m

    for community in communities:
        for i in community:
            for j in community:

                a_ij = 1 if (j in current_adj.get(i, set()) and i in current_adj.get(j, set())) else 0
                modularity += a_ij - (original_degree[i] * original_degree[j] / two_m)

    modularity /= two_m
    return modularity


def remove_edges_with_highest_betweenness(adjacency, betweenness):
    if not betweenness:
        return

    max_bw = max(betweenness.values())

    for (u, v), bw in betweenness.items():
        if abs(bw - max_bw) < 1e-10:
            if v in adjacency[u]:
                adjacency[u].remove(v)
            if u in adjacency[v]:
                adjacency[v].remove(u)


def write_betweenness(betweenness, output_file_path):

    result = sorted(
        betweenness.items(),
        key=lambda x: (-x[1], x[0][0], x[0][1])
    )

    with open(output_file_path, "w") as f:
        for (u, v), bw in result:
            f.write("('{}', '{}'), {}\n".format(u, v, round(bw, 5)))


def write_communities(communities, output_file_path):

    communities = sorted(communities, key=lambda c: (len(c), c[0]))

    with open(output_file_path, "w") as f:
        for community in communities:
            f.write(", ".join("'" + user + "'" for user in community) + "\n")


def main():
    filter_threshold = int(sys.argv[1])
    input_file_path = sys.argv[2]
    betweenness_output_file_path = sys.argv[3]
    community_output_file_path = sys.argv[4]

    sc = SparkContext.getOrCreate()
    sc.setLogLevel("ERROR")


    original_adj = build_graph(sc, input_file_path, filter_threshold)


    m = sum(len(neighbors) for neighbors in original_adj.values()) / 2.0


    original_betweenness = compute_edge_betweenness(original_adj)
    write_betweenness(original_betweenness, betweenness_output_file_path)


    current_adj = dict((node, set(neighbors)) for node, neighbors in original_adj.items())

    best_communities = connected_components(current_adj)
    best_modularity = compute_modularity(best_communities, current_adj, original_adj, m)


    while True:
        current_num_edges = sum(len(neighbors) for neighbors in current_adj.values()) / 2.0
        if current_num_edges == 0:
            break

        current_betweenness = compute_edge_betweenness(current_adj)

        if not current_betweenness:
            break


        remove_edges_with_highest_betweenness(current_adj, current_betweenness)


        communities = connected_components(current_adj)



        modularity = compute_modularity(communities, current_adj, original_adj, m)

        if modularity > best_modularity + 1e-10:
            best_modularity = modularity
            best_communities = communities

    write_communities(best_communities, community_output_file_path)

    sc.stop()


if __name__ == "__main__":
    main()