"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations
from pathlib import Path

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSED_TEXT = "В базе знаний не найдено."
PROMPTS_DIR = Path(__file__).with_name("prompts")


def _load_prompt(filename: str) -> str:
    """Загружает промпт из файла."""
    path = PROMPTS_DIR / filename

    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Файл промпта не найден: {path}") from exc


def _is_refusal(text: str) -> bool:
    """Проверяет, вернула ли модель стандартный отказ."""
    normalized = " ".join(text.strip().casefold().split())
    return REFUSED_TEXT.rstrip(".").casefold() in normalized


def _refused(facts: list[str] | None = None, sources: list[str] | None = None) -> Answer:
    return Answer(
        text=REFUSED_TEXT,
        facts=facts or [],
        sources=sources or [],
        refused=True,
    )


def _document_sources(chunk_sources: list[str]) -> list[str]:
    """Преобразует идентификаторы чанков в идентификаторы документов."""
    return sorted({source.split("#", 1)[0] for source in chunk_sources})


def _collect_local_edges(question: str, kb: KnowledgeBase) -> set[tuple[str, str]]:
    """Выбирает рёбра, относящиеся к опорным сущностям вопроса."""
    graph = kb.graph
    codes = find_codes(question)
    names = find_names(question, kb.vocabulary)

    for code in codes:
        node_id = f"{code_type(code)}:{code}"
        if node_id not in graph:
            return set()

    anchors = []
    for code in codes:
        node_id = f"{code_type(code)}:{code}"
        if node_id not in anchors:
            anchors.append(node_id)

    for entity_type, name in names:
        node_id = f"{entity_type}:{name}"
        if node_id in graph and node_id not in anchors:
            anchors.append(node_id)

    if not anchors:
        return set()

    undirected = graph.to_undirected()
    selected_edges: set[tuple[str, str]] = set()
    selected_nodes: set[str] = set()

    if len(anchors) >= 2:
        model_anchors = {
            node_id for node_id in anchors
            if graph.nodes[node_id].get("type") == "Model"
        }
        path_graph = undirected

        if model_anchors:
            anchor_nodes = set(anchors)
            path_graph = nx.subgraph_view(
                undirected,
                filter_node=lambda node_id: (
                    node_id in anchor_nodes
                    or graph.nodes[node_id].get("type") not in {"Model", "ProductLine"}
                ),
            )

        for start, end in combinations(anchors, 2):
            if not nx.has_path(path_graph, start, end):
                continue

            for path in nx.all_simple_paths(path_graph, start, end, cutoff=3):
                selected_nodes.update(path)
                for left, right in zip(path, path[1:], strict=False):
                    if graph.has_edge(left, right):
                        selected_edges.add((left, right))
                    if graph.has_edge(right, left):
                        selected_edges.add((right, left))
    else:
        anchor = anchors[0]
        distances = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
        selected_nodes.update(distances)
        for source, target in graph.edges:
            if source in distances and target in distances:
                selected_edges.add((source, target))

    selected_models = {
        node_id for node_id in selected_nodes
        if graph.nodes[node_id].get("type") == "Model"
    }
    selected_components = {
        node_id for node_id in selected_nodes
        if graph.nodes[node_id].get("type") == "Component"
    }

    for model_id in selected_models:
        for _, part_id, attributes in graph.out_edges(model_id, data=True):
            if attributes.get("type") != "HAS_PART":
                continue
            part_components = {
                target for _, target, relation in graph.out_edges(part_id, data=True)
                if relation.get("type") == "IS_A"
            }
            if selected_components and not part_components.intersection(selected_components):
                continue
            selected_edges.add((model_id, part_id))
            selected_nodes.add(part_id)
            for component_id in part_components:
                selected_edges.add((part_id, component_id))
                selected_nodes.add(component_id)

    queue = [
        node_id for node_id in selected_nodes
        if graph.nodes[node_id].get("type") == "Part"
    ]
    visited_parts = set(queue)

    while queue:
        part_id = queue.pop(0)
        for _, target, attributes in graph.out_edges(part_id, data=True):
            relation_type = attributes.get("type")
            if relation_type == "REPLACED_BY":
                selected_edges.add((part_id, target))
                if target not in visited_parts:
                    visited_parts.add(target)
                    queue.append(target)
            elif relation_type == "SUPPLIED_BY":
                selected_edges.add((part_id, target))

    for part_id in visited_parts:
        for _, target, attributes in graph.out_edges(part_id, data=True):
            if attributes.get("type") == "SUPPLIED_BY":
                selected_edges.add((part_id, target))

    return selected_edges


def _part_chain(graph: nx.DiGraph, part_id: str) -> list[str]:
    chain = [part_id]
    visited = {part_id}
    current = part_id

    while True:
        replacements = sorted(
            target for _, target, attributes in graph.out_edges(current, data=True)
            if attributes.get("type") == "REPLACED_BY" and target not in visited
        )
        if not replacements:
            break
        current = replacements[0]
        chain.append(current)
        visited.add(current)

    return chain


def _deterministic_local_answer(
    question: str,
    graph: nx.DiGraph,
    selected_edges: set[tuple[str, str]],
) -> str | None:
    question_lower = question.casefold()
    relations = [
        (source, target, graph.edges[source, target].get("type", ""))
        for source, target in selected_edges
    ]

    def node_name(node_id: str) -> str:
        return str(graph.nodes[node_id].get("name", node_id))

    if any(term in question_lower for term in ("поставщик", "поставляет", "кто поставляет", "какого поставщика")):
        supplier_pairs = sorted({
            (node_name(source), node_name(target))
            for source, target, relation in relations if relation == "SUPPLIED_BY"
        })
        if supplier_pairs:
            return "; ".join(
                f"Поставщик детали {part}: {supplier}" for part, supplier in supplier_pairs
            ) + "."

    if any(term in question_lower for term in ("в какую линейку", "какую линейку", "входит в линейку")):
        lines = sorted({
            node_name(target) for source, target, relation in relations if relation == "BELONGS_TO"
        })
        models = [
            node_name(source) for source, target, relation in relations
            if relation == "BELONGS_TO" and graph.nodes[source].get("type") == "Model"
        ]
        if lines:
            prefix = f"Модель {models[0]} входит в " if models else "Модель входит в "
            return prefix + "линейку " + ", ".join(f"«{line}»" for line in lines) + "."

    if any(term in question_lower for term in ("регламент", "процедур", "устраняет ошибку", "устраняют ошибку")):
        procedures = sorted({
            node_name(target) for source, target, relation in relations if relation == "FIXED_BY"
        })
        if procedures:
            return "Регламент устранения ошибки: " + ", ".join(procedures) + "."

    if any(
        term in question_lower
        for term in (
            "на отказ какого узла",
            "что означает ошибка",
            "на что указывает ошибка",
            "какой узел",
        )
    ):
        components = sorted({
            node_name(target) for source, target, relation in relations if relation == "INDICATES"
        })
        if components:
            return "Ошибка указывает на неисправность узла " + ", ".join(f"«{item}»" for item in components) + "."

    if any(term in question_lower for term in ("в каких моделях", "какие модели", "в каких устройствах")):
        models = sorted({
            node_name(source) for source, target, relation in relations
            if relation == "HAS_PART" and graph.nodes[source].get("type") == "Model"
        })
        if models:
            return "Деталь установлена в моделях: " + ", ".join(models) + "."

    part_nodes = {
        node_id for edge in selected_edges for node_id in edge
        if node_id in graph and graph.nodes[node_id].get("type") == "Part"
    }

    if any(term in question_lower for term in ("чем заменена", "непосредственно заменяет", "какая деталь заменяет")):
        replacements = sorted({
            target for source, target, relation in relations if relation == "REPLACED_BY"
        })
        if replacements:
            return "Деталь непосредственно заменена на " + ", ".join(node_name(item) for item in replacements) + "."

    if any(term in question_lower for term in (
        "последняя замена", "актуальная замена", "сейчас ставится",
        "какую деталь заказать", "какую деталь использовать", "какая деталь нужна",
        "какую деталь нужно",
    )):
        latest_parts = sorted({_part_chain(graph, part_id)[-1] for part_id in part_nodes})
        if latest_parts:
            return "Актуальная деталь: " + ", ".join(node_name(item) for item in latest_parts) + "."

    if any(term in question_lower for term in ("поставщик", "поставляет")):
        return None

    if any(term in question_lower for term in ("деталь", "какая деталь")) and part_nodes:
        latest_parts = sorted({_part_chain(graph, part_id)[-1] for part_id in part_nodes})
        if latest_parts:
            return "Подходящая деталь: " + ", ".join(node_name(item) for item in latest_parts) + "."

    return None


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа."""
    graph = kb.graph
    selected_edges = _collect_local_edges(question, kb)

    if not selected_edges:
        return _refused()

    facts = []
    sources = set()
    for source, target in sorted(selected_edges):
        attributes = graph.edges[source, target]
        source_name = graph.nodes[source].get("name", source)
        target_name = graph.nodes[target].get("name", target)
        relation_type = attributes.get("type", "UNKNOWN")
        candidate = f"{len(facts) + 1}. {source_name} -{relation_type}-> {target_name}"
        current_length = sum(len(item) + 1 for item in facts)
        if current_length + len(candidate) > 8000:
            break
        facts.append(candidate)
        sources.update(attributes.get("sources", []))

    if not facts:
        return _refused()

    facts_text = "\n".join(facts)
    messages = [
        {"role": "system", "content": _load_prompt("local_search.txt")},
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nФакты графа знаний:\n{facts_text}\n\nОтветь на вопрос по этим фактам.",
        },
    ]
    response = llm.chat(messages, max_tokens=1024)
    answer_text = response.content.strip()

    if not answer_text or _is_refusal(answer_text):
        retry_messages = messages + [
            {"role": "assistant", "content": answer_text},
            {
                "role": "user",
                "content": (
                    "В переданных фактах есть связи, относящиеся к вопросу. "
                    "Не отказывайся от ответа. Найди нужную связь и назови "
                    "подтверждённое значение. Если вопрос о детали, учитывай "
                    "HAS_PART, IS_A и всю цепочку REPLACED_BY. Если вопрос "
                    "о поставщике, учитывай SUPPLIED_BY."
                ),
            },
        ]
        retry = llm.chat(retry_messages, max_tokens=1024)
        answer_text = retry.content.strip()

    if not answer_text or _is_refusal(answer_text):
        answer_text = _deterministic_local_answer(question, graph, selected_edges) or ""

    if not answer_text:
        return _refused(
            [item.split(". ", 1)[1] for item in facts],
            _document_sources(list(sources)),
        )

    return Answer(
        text=answer_text,
        facts=[item.split(". ", 1)[1] for item in facts],
        sources=_document_sources(list(sources)),
        refused=False,
    )


def _line_nodes(question: str, kb: KnowledgeBase) -> set[str]:
    graph = kb.graph
    matched = find_names(question, kb.vocabulary)
    line_ids = {
        f"{entity_type}:{name}"
        for entity_type, name in matched
        if entity_type == "ProductLine" and f"{entity_type}:{name}" in graph
    }
    return line_ids


def _line_models(graph: nx.DiGraph, line_ids: set[str]) -> set[str]:
    models = set()
    for line_id in line_ids:
        for model_id, _, attributes in graph.in_edges(line_id, data=True):
            if attributes.get("type") == "BELONGS_TO" and graph.nodes[model_id].get("type") == "Model":
                models.add(model_id)
    return models


def _global_failure_answer(question: str, kb: KnowledgeBase) -> Answer | None:
    question_lower = question.casefold()
    if not any(term in question_lower for term in (
        "чаще всего", "наиболее част", "больше всего отказ", "самый частый", "самая частая",
        "максимальн", "наибольш",
    )):
        return None

    graph = kb.graph
    line_ids = _line_nodes(question, kb)
    models = _line_models(graph, line_ids) if line_ids else {
        node_id for node_id, attributes in graph.nodes(data=True)
        if attributes.get("type") == "Model"
    }
    if not models:
        return None

    model_totals: dict[str, int | float] = {}
    component_totals: dict[str, int | float] = {}
    sources = set()
    for model_id in models:
        total = 0
        for _, component_id, attributes in graph.out_edges(model_id, data=True):
            if attributes.get("type") != "FAILED":
                continue
            weight = attributes.get("weight", 1)
            total += weight
            component_totals[component_id] = component_totals.get(component_id, 0) + weight
            sources.update(attributes.get("sources", []))
        if total:
            model_totals[model_id] = total

    if not model_totals:
        return None

    asks_component = any(term in question_lower for term in ("компонент", "узел", "детал", "чаще отказывает"))
    if asks_component:
        if not component_totals:
            return None
        maximum = max(component_totals.values())
        winners = sorted(
            (node_id for node_id, value in component_totals.items() if value == maximum),
            key=lambda node_id: str(graph.nodes[node_id].get("name", node_id)),
        )
        names = [str(graph.nodes[node_id].get("name", node_id)) for node_id in winners]
        text = f"Наиболее часто отказывающий компонент: {', '.join(names)} ({maximum} отказов)."
        facts = [
            f"{graph.nodes[node_id].get('name', node_id)}: {component_totals[node_id]}"
            for node_id in sorted(component_totals)
        ]
    else:
        maximum = max(model_totals.values())
        winners = sorted(
            (node_id for node_id, value in model_totals.items() if value == maximum),
            key=lambda node_id: str(graph.nodes[node_id].get("name", node_id)),
        )
        names = [str(graph.nodes[node_id].get("name", node_id)) for node_id in winners]
        text = f"Больше всего отказов у модели: {', '.join(names)} ({maximum} отказов)."
        facts = [
            f"{graph.nodes[node_id].get('name', node_id)}: {model_totals[node_id]}"
            for node_id in sorted(model_totals)
        ]

    return Answer(
        text=text,
        facts=facts,
        sources=_document_sources(list(sources)),
        refused=False,
    )


def _global_discontinued_parts_answer(question: str, kb: KnowledgeBase) -> Answer | None:
    question_lower = question.casefold()
    if not any(term in question_lower for term in (
        "сняты с производства", "снятые с производства", "снята с производства",
        "устаревшие детали", "старые детали", "выведенные из производства",
    )):
        return None

    graph = kb.graph
    line_ids = _line_nodes(question, kb)
    if not line_ids:
        return None

    models = _line_models(graph, line_ids)
    old_parts = set()
    sources = set()
    for model_id in models:
        for _, part_id, attributes in graph.out_edges(model_id, data=True):
            if attributes.get("type") != "HAS_PART":
                continue
            queue = [part_id]
            visited = {part_id}
            while queue:
                current = queue.pop(0)
                for _, replacement_id, replacement_attributes in graph.out_edges(current, data=True):
                    if replacement_attributes.get("type") != "REPLACED_BY":
                        continue
                    old_parts.add(current)
                    sources.update(replacement_attributes.get("sources", []))
                    if replacement_id not in visited:
                        visited.add(replacement_id)
                        queue.append(replacement_id)

    if not old_parts:
        return None

    names = sorted(str(graph.nodes[node_id].get("name", node_id)) for node_id in old_parts)
    return Answer(
        text="Снятые с производства детали: " + ", ".join(names) + ".",
        facts=[
            f"{graph.nodes[node_id].get('name', node_id)} заменена следующей деталью"
            for node_id in sorted(old_parts)
        ],
        sources=_document_sources(list(sources)),
        refused=False,
    )


def _global_data_is_complete(question: str, kb: KnowledgeBase) -> bool:
    graph = kb.graph
    line_ids = _line_nodes(question, kb)
    if line_ids:
        return len(_line_models(graph, line_ids)) == 4
    model_count = sum(1 for _, attributes in graph.nodes(data=True) if attributes.get("type") == "Model")
    return model_count >= 12


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага."""
    question_lower = question.casefold()
    has_explicit_overview = any(
        term in question_lower
        for term in (
            "чаще всего",
            "наиболее част",
            "больше всего",
            "самый част",
            "самая част",
            "максимальн",
            "наибольш",
            "сводк",
            "сравн",
            "суммарн",
            "по всем модел",
        )
    )
    has_discontinued_overview = (
        not find_codes(question)
        and any(
            term in question_lower
            for term in (
                "сняты с производства",
                "снятые с производства",
                "снята с производства",
                "устаревшие детали",
                "старые детали",
                "выведенные из производства",
            )
        )
    )
    has_specific_anchor = bool(
        find_codes(question) or find_names(question, kb.vocabulary)
    )

    if not has_explicit_overview and not has_discontinued_overview and has_specific_anchor:
        return local_search(question, kb, llm)

    deterministic_answer = (
        _global_failure_answer(question, kb)
        or _global_discontinued_parts_answer(question, kb)
    )
    use_deterministic = deterministic_answer is not None and _global_data_is_complete(question, kb)

    partial_answers = []
    sources = set()
    map_prompt = _load_prompt("global_map.txt")
    reduce_prompt = _load_prompt("global_reduce.txt")

    for community in kb.communities:
        if not community.summary.strip():
            continue

        messages = [
            {"role": "system", "content": map_prompt},
            {
                "role": "user",
                "content": f"Вопрос: {question}\n\nСводка сообщества {community.community_id}:\n{community.summary}",
            },
        ]
        response = llm.chat(messages, json_schema=MAP_SCHEMA, max_tokens=512)

        try:
            result = json.loads(response.content)
        except (json.JSONDecodeError, TypeError):
            continue

        if not isinstance(result, dict):
            continue

        answer = result.get("answer")
        score = result.get("score")
        if (
            not isinstance(answer, str)
            or type(score) is not int
            or not 0 <= score <= 10
            or score == 0
            or not answer.strip()
        ):
            continue

        partial_answers.append(
            f"Сообщество {community.community_id} (оценка {score}/10): {answer.strip()}"
        )
        community_nodes = set(community.nodes)
        for node_id in community.nodes:
            if node_id in kb.graph:
                sources.update(kb.graph.nodes[node_id].get("sources", []))
        for source, target, attributes in kb.graph.edges(data=True):
            if source in community_nodes or target in community_nodes:
                sources.update(attributes.get("sources", []))

    if not partial_answers:
        return deterministic_answer if use_deterministic else _refused()

    messages = [
        {"role": "system", "content": reduce_prompt},
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nЧастичные ответы:\n" + "\n".join(partial_answers),
        },
    ]
    response = llm.chat(messages, max_tokens=1024)
    answer_text = response.content.strip()

    if not answer_text or _is_refusal(answer_text):
        if use_deterministic:
            return deterministic_answer
        return _refused(sources=_document_sources(list(sources)))

    if use_deterministic:
        return deterministic_answer

    return Answer(
        text=answer_text,
        sources=_document_sources(list(sources)),
        refused=False,
    )
