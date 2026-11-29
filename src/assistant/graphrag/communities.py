"""Сообщества графа и их сводки. Требование FR-3."""

from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes)

    for source, target, attributes in graph.edges(data=True):
        weight = attributes.get("weight", 1)

        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    groups = nx.community.louvain_communities(
        undirected,
        weight="weight",
        seed=42,
    )

    ordered_groups = sorted(
        (sorted(group) for group in groups),
        key=lambda nodes: tuple(nodes),
    )

    return [
        Community(community_id, nodes)
        for community_id, nodes in enumerate(ordered_groups)
    ]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    nodes = set(community.nodes)

    model_lines: dict[str, set[str]] = defaultdict(set)
    for source, target, attributes in graph.edges(data=True):
        if attributes.get("type") == "BELONGS_TO":
            source_name = str(graph.nodes[source].get("name", source))
            target_name = str(graph.nodes[target].get("name", target))
            model_lines[source_name].add(target_name)

    node_lines = []
    for node_id in sorted(nodes):
        if node_id not in graph:
            continue
        attributes = graph.nodes[node_id]
        node_lines.append(
            f"- {attributes.get('type', '')}: "
            f"{attributes.get('name', node_id)}"
        )

    edge_lines = []
    model_failures: dict[str, int] = defaultdict(int)
    model_failure_details: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    line_component_failures: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    model_parts: dict[str, set[str]] = defaultdict(set)
    model_part_chains: dict[str, set[str]] = defaultdict(set)
    line_discontinued: dict[str, set[str]] = defaultdict(set)
    replacements: set[tuple[str, str]] = set()
    suppliers: set[tuple[str, str]] = set()
    totals: dict[tuple[str, str], int | float] = defaultdict(int)

    edges = sorted(
        graph.edges(data=True),
        key=lambda edge: (edge[0], edge[1], edge[2].get("type", "")),
    )

    for source, target, attributes in edges:
        if source not in nodes and target not in nodes:
            continue

        relation_type = attributes.get("type", "UNKNOWN")
        weight = attributes.get("weight", 1)
        source_name = str(graph.nodes[source].get("name", source))
        target_name = str(graph.nodes[target].get("name", target))
        source_type = graph.nodes[source].get("type", "")
        target_type = graph.nodes[target].get("type", "")

        edge_lines.append(
            f"- {source_type} {source_name} "
            f"-[{relation_type}, вес {weight}]-> "
            f"{target_type} {target_name}"
        )

        if source in nodes:
            totals[(relation_type, target)] += weight

        if source in nodes and relation_type == "FAILED" and source_type == "Model":
            model_failures[source_name] += weight
            model_failure_details[source_name][target_name] += weight
            for line_name in model_lines.get(source_name, {"неизвестная линейка"}):
                line_component_failures[line_name][target_name] += weight

        if source in nodes and relation_type == "HAS_PART" and source_type == "Model":
            model_parts[source_name].add(target_name)
            chain = [target]
            visited = {target}
            current = target
            while True:
                next_parts = sorted(
                    replacement_target
                    for _, replacement_target, replacement_attributes in graph.out_edges(current, data=True)
                    if replacement_attributes.get("type") == "REPLACED_BY"
                    and replacement_target not in visited
                )
                if not next_parts:
                    break
                current = next_parts[0]
                chain.append(current)
                visited.add(current)
            chain_names = [str(graph.nodes[item].get("name", item)) for item in chain]
            model_part_chains[source_name].add(" -> ".join(chain_names))
            if len(chain_names) > 1:
                for line_name in model_lines.get(source_name, set()):
                    for old_name in chain_names[:-1]:
                        line_discontinued[line_name].add(old_name)
            for old_part, new_part in zip(chain, chain[1:], strict=False):
                replacements.add((
                    str(graph.nodes[old_part].get("name", old_part)),
                    str(graph.nodes[new_part].get("name", new_part)),
                ))
            for chain_part in chain:
                for _, supplier_id, supplier_attributes in graph.out_edges(chain_part, data=True):
                    if supplier_attributes.get("type") == "SUPPLIED_BY":
                        suppliers.add((
                            str(graph.nodes[chain_part].get("name", chain_part)),
                            str(graph.nodes[supplier_id].get("name", supplier_id)),
                        ))

        if source in nodes and relation_type == "REPLACED_BY" and source_type == "Part":
            replacements.add((source_name, target_name))

        if source in nodes and relation_type == "SUPPLIED_BY" and source_type == "Part":
            suppliers.add((source_name, target_name))

    model_failure_lines = []
    for model_name, total in sorted(
        model_failures.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        lines = ", ".join(sorted(model_lines.get(model_name, set()))) or "не указана"
        details = ", ".join(
            f"{component}: {count}"
            for component, count in sorted(
                model_failure_details[model_name].items(),
                key=lambda item: (-item[1], item[0]),
            )
        )
        model_failure_lines.append(
            f"- {model_name} (линейка {lines}): всего {total} отказов ({details})"
        )

    line_component_lines = []
    for line_name, comp_counts in sorted(line_component_failures.items()):
        details = ", ".join(
            f"{comp}: {cnt}"
            for comp, cnt in sorted(comp_counts.items(), key=lambda item: (-item[1], item[0]))
        )
        line_component_lines.append(f"- Линейка {line_name}: {details}")

    discontinued_lines = [
        f"- Линейка {line_name}: сняты с производства {', '.join(sorted(parts))}"
        for line_name, parts in sorted(line_discontinued.items())
    ]

    part_chain_lines = [
        f"- {model} (линейка {', '.join(sorted(model_lines.get(model, {'не указана'})))}): {chain}"
        for model, chains in sorted(model_part_chains.items())
        for chain in sorted(chains)
    ]

    supplier_lines = [
        f"- {part}: {supplier}"
        for part, supplier in sorted(suppliers)
    ]

    facts = (
        "Отказы по моделям (точные числа):\n"
        + ("\n".join(model_failure_lines) or "- нет")
        + "\n\nОтказы по компонентам в разрезе линеек (точные числа):\n"
        + ("\n".join(line_component_lines) or "- нет")
        + "\n\nСнятые с производства детали по линейкам:\n"
        + ("\n".join(discontinued_lines) or "- нет")
        + "\n\nДетали и цепочки замен по моделям:\n"
        + ("\n".join(part_chain_lines) or "- нет")
        + "\n\nПоставщики деталей:\n"
        + ("\n".join(supplier_lines) or "- нет")
        + "\n\nСущности сообщества:\n"
        + ("\n".join(node_lines) or "- нет")
        + "\n\nСвязи сообщества:\n"
        + ("\n".join(edge_lines[:80]) or "- нет")
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Ты составляешь предельно сжатую фактологическую сводку сообщества графа знаний. "
                "Используй только переданные факты и точные числа. "
                "Обязательно перечисли без сокращений: "
                "1) все строки отказов по моделям с указанием линейки и точных чисел по каждому узлу; "
                "2) все строки отказов по компонентам в разрезе линеек с числами; "
                "3) все снятые с производства детали по каждой линейке; "
                "4) цепочки замен деталей и поставщиков. "
                "Не пиши общих фраз и вступлений. Уложись строго в 140 слов."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Сообщество {community.community_id}.\n\n"
                f"{facts}\n\n"
                "Сформируй компактную сводку до 140 слов."
            ),
        },
    ]

    response = llm.chat(messages, max_tokens=512)
    return " ".join(response.content.split()[:150])
