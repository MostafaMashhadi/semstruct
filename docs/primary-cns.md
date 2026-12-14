# Primary candidate networks

A primary candidate network is a join tree of tuple sets on the foreign-key graph. Tuple sets come from the database: a relation or attribute whose name matches a keyword, or the cells of one attribute that contain it. The tree has at most five relations. Every keyword appears once. Two value keywords share one node only when they occur together in one row, because that row is their tuple set. A relation with no keyword is kept only when it connects keyword relations, and it is never a leaf. The same tree and the same keyword assignment are stored once. A relation may also occur in two nodes, once for each of two keyword groups that lie in different rows of it. Such a network stores its join edges, each with the foreign key it uses. When one node is joined to two nodes of the same relation, the two joins use different foreign keys, because one key would force the two nodes to be the same row. A node set counts as a link only when it has such a tree. The files are `outputs/<dataset>/networks/primary-cns.json`. The IMDb file is about 162 MB, above GitHub's limit, so it stays on disk and is not in the repository. Regenerate it with `semstruct cns --dataset imdb`. That file was generated before a relation could appear in two nodes, so its row of the next table counts none.

| Database | Topics | With networks | Without networks | Networks | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mondial | 50 | 48 | 2 | 3,823 | 0 | 9 | 877 |
| IMDb | 50 | 50 | 0 | 60,339 | 3 | 39.5 | 42,190 |
| Wikipedia | 50 | 50 | 0 | 4,635 | 1 | 16.5 | 1,202 |

| Database | Networks with a repeated relation | Topics with such a network |
| --- | ---: | ---: |
| Mondial | 1,125 | 16 |
| IMDb | 0 | 0 |
| Wikipedia | 2,721 | 22 |

| Database | Size 1 | Size 2 | Size 3 | Size 4 | Size 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | 58 | 191 | 648 | 947 | 1,979 |
| IMDb | 83 | 576 | 2,292 | 17,982 | 39,406 |
| Wikipedia | 108 | 187 | 679 | 1,327 | 2,334 |

| Database | Relation | Attribute | Value | Free relations | Value match median | Value match maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mondial | 645 | 728 | 11,186 | 4,617 | 2 | 283 |
| IMDb | 16,849 | 17,352 | 688,747 | 12,426 | 473 | 104,468 |
| Wikipedia | 18 | 0 | 21,032 | 3,974 | 42 | 5,237 |

Minimum, median, and maximum count every topic, including topics with no network. A value match count is the number of cells in that attribute which contain the keyword. The network stores the count, not the cells.

Mondial topics with no network: 27 (nigeria gdp), 34 (suriname ethnic_group).
IMDb: every topic has at least one network.
Wikipedia: every topic has at least one network.

The comparison charts use a logarithmic vertical axis so the smaller databases stay visible. The number printed on each bar is the exact count.

## Figures

![Networks per database](figures/cn-networks.png)

![Network size](figures/cn-size.png)

![Keyword roles](figures/cn-roles.png)

![Networks per topic](figures/cn-per-topic.png)

![Value tuple-set size](figures/cn-match-count.png)
