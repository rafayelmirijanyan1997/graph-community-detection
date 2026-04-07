import sys
from pyspark import SparkContext
from pyspark.sql import SparkSession
from graphframes import GraphFrame


def main():
    filter_threshold = int(sys.argv[1])
    input_file_path = sys.argv[2]
    output_file_path = sys.argv[3]

    sc = SparkContext.getOrCreate()
    sc.setLogLevel("ERROR")
    spark = SparkSession.builder.getOrCreate()

    raw = sc.textFile(input_file_path)
    header = raw.first()

    data = (
        raw.filter(lambda line: line != header)
           .map(lambda line: line.strip().split(","))
           .map(lambda x: (x[1], x[0]))   
           .cache()
    )

    
    user_pairs = (
        data.join(data)
            .map(lambda x: x[1])                    
            .filter(lambda x: x[0] < x[1])         
            .map(lambda x: (x, 1))
            .reduceByKey(lambda a, b: a + b)
            .filter(lambda x: x[1] >= filter_threshold)
            .map(lambda x: x[0])
            .cache()
    )

    
    edges_rdd = user_pairs.flatMap(lambda x: [(x[0], x[1]), (x[1], x[0])]).distinct().cache()

    
    vertices_rdd = edges_rdd.flatMap(lambda x: [x[0], x[1]]).distinct()

    vertices_df = vertices_rdd.map(lambda x: (x,)).toDF(["id"])
    edges_df = edges_rdd.toDF(["src", "dst"])

    g = GraphFrame(vertices_df, edges_df)
    result = g.labelPropagation(maxIter=5)

    communities = (
        result.rdd
              .map(lambda row: (row["label"], row["id"]))
              .groupByKey()
              .mapValues(lambda members: sorted(list(members)))
              .map(lambda x: x[1])
              .sortBy(lambda community: (len(community), community[0]))
              .collect()
    )

    with open(output_file_path, "w") as f:
        for community in communities:
            f.write(", ".join("'" + user + "'" for user in community) + "\n")

    sc.stop()


if __name__ == "__main__":
    main()