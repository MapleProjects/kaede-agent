# Workflows v2 — diseño

Objetivo: que un workflow sea un **plan ejecutable verificado**, no un texto que el LLM
re-interpreta cada vez. Un workflow que sirvió al 100% no se toca; uno que falló o cambió
se revisa. Sin contador de usos.

Referencias al código actual (2026-12-20):
`crates/kaede-memory/src/workflow.rs`, `crates/kaede-memory/src/engine.rs`,
`crates/kaede-memory/src/types.rs`, `crates/kaede-tools/src/workflow_tool.rs`,
`crates/kaede-agentd/src/daemon.rs`, `crates/kaede-agentd/src/agent_guard.rs`,
`crates/kaede-core/src/steps.rs`, `crates/kaede-core/src/protocol.rs`.

---

## 1. Modelo de datos y contrato de herramienta

### 1.1 Qué se elimina

| Actual | Motivo |
|---|---|
| `workflow_runs` (contador) | No aporta señal: `daemon.rs:2740` lo incrementa para todo match aunque no se use. Se sustituye por `verified_rev`. |
| `record_workflow_run` (`workflow.rs:634`) | Reemplazado por `confirm`, idempotente y sin contador. |
| `optimize` como acción pública | Se parte en `revise` (cambió algo) y `confirm` (sirvió 100%). |
| Tag `"workflow"` auto-añadido (`workflow.rs:394-396`) | Es la causa del falso positivo: `tag_overlap` hace `query_lower.contains(tag)` (`engine.rs:1804`), así que cualquier prompt con la palabra "workflow" matchea todos los workflows. El `kind` ya identifica el nodo; el tag es redundante. |
| `tag_overlap` / `keyword_overlap` por substring (`engine.rs:1799-1822`) | Pasan a comparación por tokens normalizados. |

### 1.2 Estructuras nuevas

```rust
// crates/kaede-memory/src/types.rs

/// Un paso del workflow: outcome + cómo se comprueba.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowStep {
    /// Outcome en lenguaje natural ("El PDF existe y pypdf extrae la letra").
    pub text: String,
    /// Postcondición que el agente debe confirmar en la nota al cerrar el paso.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
    /// Comprobación automática que ejecuta el daemon al cerrar el paso.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<Verify>,
}

/// Verificación determinista ejecutable por el daemon (sin LLM).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Verify {
    FileExists { path: String },
    FileContains { path: String, pattern: String },
    BashExit0 { cmd: String },
    HttpOk { url: String },
}

/// Workflow devuelto por preflight / find / get.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowMatch {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub score: f32,
    /// Cuándo aplica (frases de intención del usuario).
    pub trigger: String,
    pub steps_count: usize,
    pub revision: u64,
    /// Última revisión confirmada como 100% exacta.
    /// `verified_rev == revision` => confiable. `verified_rev < revision` => editado, sin re-verificar.
    pub verified_rev: u64,
    pub last_verified_at: Option<String>,
    /// Cuerpo completo SOLO cuando se pide con `get` o `apply`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub text: String,
}
```

Payload en Qdrant (`kind = "workflow"`):

```
workflow_title, workflow_trigger,
workflow_steps: [ {text, check?, verify?}, ... ],   // acepta array de strings por compat
workflow_observations: [...], workflow_avoid: [...],
workflow_revision, workflow_verified_rev, workflow_last_verified_at,
workflow_last_change, scope, project, status
```

`workflow_steps_count` se deriva de `workflow_steps.len()`; no se duplica.

### 1.3 Contrato de la herramienta `workflow`

| Acción | Args | Devuelve | Coste |
|---|---|---|---|
| `find` | `query`, `limit` | Candidatos: `id, title, trigger, steps_count, rev, verified, score`. **Sin cuerpo.** | ~60 tokens/candidato |
| `get` | `id` | Cuerpo completo: pasos con `check`/`verify`, observations, avoid. | ~300-600 tokens |
| `apply` | `id` | Materializa el plan en `update_steps` y ata la sesión al workflow. | 0 tokens extra |
| `save` | `title, trigger, steps[], observations[], avoid[], scope, project` | Crea o fusiona (dedup actual). | — |
| `revise` | `id, reason, steps?, add_observations?, add_avoid?` | `revision += 1`, `verified_rev` intacto. | — |
| `confirm` | `id` | `verified_rev = revision`, `last_verified_at = now`. Idempotente. | — |
| `none` | `reason` | Declara que ningún workflow aplica en este turno (abre el gate de planificación). | — |
| `list` | `limit` | Igual que hoy, sin `runs`. | — |

Reglas duras:

1. `confirm` **no edita nada**. Si el workflow sirvió al 100%, no se toca.
2. `revise` es la única vía de edición y exige `reason`.
3. `apply` es la única forma de convertir un workflow en plan; no hay traducción manual.
4. `find` nunca devuelve cuerpos: el cuerpo se paga solo cuando se usa.

---

## 2. Gate de planificación: consulta obligatoria de workflows

Problema actual: el preflight inyecta workflows por similitud semántica y el agente decide
si los usa. No hay ningún punto donde el sistema **exija** mirar si la tarea ya se resolvió
antes. Y como el preflight inyecta el cuerpo completo, el coste se paga aunque no se use.

### 2.1 Dos momentos distintos

**A. Preflight (turno, antes del LLM)** — solo señal barata:
- `recall` con `kinds=["workflow"]`, `limit=3`, umbral `WORKFLOW_PREFLIGHT_MIN_SCORE_NO_ENTITY = 0.44`
  y `WITH_MATCH = 0.34` **solo si hay solapamiento real por tokens** (no substring).
- Se inyecta **título + trigger + steps_count + verified** (≈60 tokens por candidato).
  Nunca el cuerpo.
- Si no hay candidatos, no se inyecta nada de workflows (se elimina el
  `<kaede_workflow_directive>` genérico que hoy gasta tokens en cada turno).

**B. Gate de planificación (dentro del turno, al crear el plan)** — la exigencia real:

El daemon intercepta la primera llamada a `update_steps` con `action="set"` (o `add_tasks`
cuando el árbol está vacío) en un turno humano. Antes de aplicar el comando comprueba el
estado del turno:

```
workflow_consulted_this_turn =
    se llamó workflow(find|get|apply|none) con éxito en este turno
    OR el preflight trajo candidatos con score >= 0.44 (se consideran ya evaluados)
```

Si `workflow_consulted_this_turn == false` **y** el plan tiene ≥3 nodos accionables:

```
[workflow gate] Antes de fijar el plan: llama `workflow(action="find", query="<resumen de la tarea>")`.
Si algún candidato aplica, `workflow(action="apply", id=...)` materializa sus pasos en el checklist.
Si ninguno aplica, `workflow(action="none", reason="...")` y continúa con tu plan.
```

El comando `update_steps` **no se aplica** en esa llamada (se devuelve el gate como resultado
de la herramienta). El agente reintenta con el plan ya informado. Coste: una llamada extra
(~40 tokens de salida) solo en turnos con plan nuevo; a cambio, la tasa de reutilización deja
de depender de la semántica del embedding.

Excepciones (no disparan gate):
- turnos de sistema/subagente;
- planes de ≤2 nodos accionables (triviales);
- sesiones donde ya se aplicó un workflow (`workflow_applied_this_turn`);
- `action="update"` / `add_subtasks` sobre un plan existente (no es planificación nueva).

### 2.2 `workflow(action="apply")` — el puente plan ↔ workflow

`apply` hace tres cosas en una sola llamada:

1. Carga el workflow y valida `verified_rev == revision` (si no, avisa: "workflow editado,
   sin re-verificar; sus checks pueden estar obsoletos").
2. Construye el árbol de `StepItem` con los `text` como títulos y los `check` como `note`
   inicial, y lo aplica vía `apply_step_command` (mismo camino que `update_steps`, con la
   misma política: títulos outcome, no comandos).
3. Persiste en la sesión `active_workflow = {id, revision}` para que el cierre del turno
   sepa qué workflow evaluar.

`apply` es idempotente: si ya hay un workflow aplicado en el turno, devuelve el estado actual.

### 2.3 Puntos de código

| Cambio | Archivo |
|---|---|
| `workflow_consulted_this_turn` en `TurnProgressMonitor` (ya existe `consulted_memory`; se añade el flag específico y `workflow_applied`) | `crates/kaede-agentd/src/agent_guard.rs:18-30` |
| Interceptar `update_steps` en `AgentCallbacks::update_steps` antes de `apply_step_command` | `crates/kaede-agentd/src/daemon.rs:3718` |
| `active_workflow` en la sesión (columna o campo en `Session`) | `crates/kaede-agentd/src/store.rs` |
| Preflight devuelve solo cabeceras | `crates/kaede-memory/src/engine.rs:493-626` |
| `render` deja de abrir cuerpo para `kind="workflow"` (`WORKFLOW_FULL_SCORE`) | `crates/kaede-memory/src/engine.rs:1679-1682` |

### 2.4 El workflow ES un nodo de memoria (y por qué hoy no se comporta como tal)

Ya vive en la misma colección Qdrant (`kaede-memory`), con el mismo embedder
(`jina-embeddings-v2-base-es`, 768 dims) y el mismo pipeline de `recall`. Eso es correcto y
se mantiene: **no se crea una colección aparte**. Lo que falla es *qué se vectoriza* y *qué se
devuelve*.

Hoy (`workflow.rs:438-441`):

```rust
let embed_head: String = body.chars().take(1200).collect();
let vector = self.embedder.embed_one(&format!("{summary}\n{trigger}\n{embed_head}"), ...);
```

El vector se construye con 1200 caracteres del **cuerpo**. Consecuencia: el embedding
representa "qué dice el workflow", no "cuándo aplica". Dos workflows con pasos parecidos
pero disparadores distintos quedan casi idénticos en el espacio; y un workflow de 6 pasos
largos domina el vector con texto que el agente nunca debería leer para decidir.

Cambio: vectorizar solo el **descriptor** (lo que un humano leería para decidir si aplica):

```
descriptor = title + "\n" + trigger + "\n" + step_titles.join(" · ")
```

- `trigger` pasa a ser obligatorio y se escribe en frases de intención del usuario
  ("generar un pdf con texto largo", "desbloquear el greeter sddm"), no en jerga técnica.
- El cuerpo (`steps` con `check`/`verify`, `observations`, `avoid`) **no entra en el vector**.
  Se guarda en el payload y se sirve solo con `get`/`apply`.
- `workflow_summary` (el string que se muestra en el recall) se acorta a una línea:
  `Workflow: <title> — <trigger> (N pasos, rev R, verificado|sin verificar)`.

Así el recall se comporta exactamente como la memoria: 1000 workflows → top-3 por similitud
semántica → el agente lee 3 líneas (~60 tokens) y elige. El cuerpo se paga una sola vez y
solo si se usa.

Nota de compatibilidad: los workflows existentes se re-vectorizan en la migración
(§5.2) con el descriptor derivado de su `workflow_title` + `workflow_trigger` +
primeros 8 `workflow_steps`. Los que no tengan `trigger` se marcan `verified_rev = 0`
hasta que se revisen.

### 2.5 Decisión: sin auto-apply (2026-12-21)

**Descartado.** El daemon NO aplica un workflow por su cuenta, ni siquiera cuando hay un
único candidato con score alto y `verified_rev == revision`. Ya se probó antes y funciona
mal: el score semántico no distingue "esta tarea es exactamente este flujo" de "esta tarea
se parece", así que el plan materializado sale con pasos que no corresponden y luego hay
que deshacerlo (peor que no aplicarlo).

Consecuencias de diseño, que quedan fijas:

- La única vía de convertir un workflow en plan es `workflow(action="apply", id=...)`
  llamada por el agente. No hay atajo implícito en el preflight ni en el gate.
- El gate de planificación sigue siendo una **exigencia de decisión**, no de aplicación:
  se abre con `apply` (si aplica) o con `none` (si no). Un candidato único y verificado
  no exime de esa llamada.
- El preflight solo aporta cabeceras + ids; el agente decide. Si el candidato es un falso
  positivo, `none` cuesta ~40 tokens y no contamina el checklist.
- Cualquier intento futuro de "aplicar automáticamente si hay confianza" debe medirse
  contra este antecedente: la precisión del score no es suficiente señal para mutar el
  plan del usuario sin decisión explícita.

---

## 3. Cumplimiento verificable de pasos y checks

Problema: hoy el workflow es texto y el checklist es otra estructura; nada garantiza que los
pasos ejecutados sean los del workflow. El `note` de cierre es prosa libre
(`is_valid_evidence_note`, `steps.rs:588`, solo exige ≥12 chars y ≥1 palabra no vaga).

### 3.1 Tres niveles de check, de barato a caro

| Nivel | Quién lo evalúa | Coste | Cuándo se usa |
|---|---|---|---|
| `check` (texto) | El agente, al escribir el `note` de cierre | 0 | Siempre que el paso tenga `check` |
| `verify` (determinista) | El daemon, en `update_steps` al cerrar el paso | 0 tokens | Cuando la postcondición es observable (`FileExists`, `FileContains`, `BashExit0`, `HttpOk`) |
| Revisión semántica | LLM juez en el cierre del turno | ~200 tokens | Solo si el workflow falló o el usuario reportó problema |

### 3.2 Flujo de cierre de un paso con `verify`

En `AgentCallbacks::update_steps` (`daemon.rs:3718`), antes de `apply_step_command`:

1. Se resuelve el nodo objetivo y se comprueba si pertenece al workflow aplicado
   (`session.active_workflow` + mapeo `step_index → node_id` guardado por `apply`).
2. Si el nodo tiene `verify`, se ejecuta **antes** de aceptar `status="done"`:
   - `FileExists { path }` → `Path::exists()` (expande `~`).
   - `FileContains { path, pattern }` → lee el archivo y busca el patrón (regex o literal).
   - `BashExit0 { cmd }` → `bash -lc <cmd>` con timeout 30 s, exige exit 0.
   - `HttpOk { url }` → GET con timeout 10 s, exige 2xx.
3. Si falla: el comando **no se aplica** y se devuelve

```
[verify failed] Paso 3 'El PDF existe y pypdf extrae la letra': FileExists(/tmp/x.pdf) → no existe.
Corrige el paso o, si el check del workflow está mal, `workflow(action="revise", id=..., reason="check obsoleto: ...")`.
```

4. Si pasa: se aplica el `done` y el `note` se prefija con la evidencia automática
   (`[verify ok: FileExists(/tmp/x.pdf)] <note del agente>`), de modo que el `note` deja de
   ser prosa y pasa a ser evidencia.

`verify` es opcional por paso. Un workflow sin `verify` sigue funcionando con `check` textual;
la diferencia es que el `check` es una instrucción al agente y `verify` es una garantía.

### 3.3 Reglas de autoría de checks

- `check` debe ser una **postcondición observable**, no una acción:
  "el PDF existe y contiene la letra completa" ✅ / "generar el PDF" ❌.
- `verify` solo se añade cuando es determinista y barato (<1 s). Si la comprobación requiere
  criterio, va en `check` y se evalúa en el cierre del turno.
- `save` y `revise` validan que todo `verify` sea ejecutable (ruta absoluta o `~`, comando sin
  `sudo`, URL http/https). Un `verify` inválido se descarta con aviso, no rompe el guardado.
- Límite: máx. 24 pasos, máx. 1 `verify` por paso, 240 chars por `check`.

### 3.4 Puntos de código

| Cambio | Archivo |
|---|---|
| `WorkflowStep` + `Verify` + parseo desde payload (acepta strings legacy) | `crates/kaede-memory/src/workflow.rs:150-160` (`json_str_vec` → `json_steps`) |
| `render_workflow_body` imprime `check`/`verify` por paso | `crates/kaede-memory/src/workflow.rs:104-148` |
| Ejecutor de `Verify` (nuevo módulo) | `crates/kaede-agentd/src/verify.rs` (nuevo) |
| Hook de verificación en el cierre de paso | `crates/kaede-agentd/src/daemon.rs:3718` |
| `apply` guarda `step_index → node_id` | `crates/kaede-agentd/src/daemon.rs` + `store.rs` |

---

## 4. Ciclo de evaluación post-tarea (100% exacto vs editar)

Regla del usuario, que sustituye al contador de `runs`:

> Al terminar cualquier tarea se evalúa si el workflow sirvió al 100%. Si sirvió, **no se
> edita**. Si apareció un problema, una observación o algo cambió, se edita — pero solo
> entonces.

### 4.1 Señales objetivas que el daemon ya tiene

Al cerrar el turno, si `session.active_workflow = Some(wf)`, el daemon calcula sin LLM:

```
steps_total      = wf.steps.len()
steps_done       = nodos del mapeo con status done
steps_skipped    = nodos con status skipped
steps_failed     = nodos con status failed
verify_failures  = nº de veces que un verify rechazó un done en este turno
extra_nodes      = nodos del checklist que no vienen del workflow (añadidos por el agente)
tool_calls       = monitor.total_calls
failures         = monitor.failures_summary
```

### 4.2 Veredicto determinista

| Condición | Veredicto | Acción |
|---|---|---|
| `steps_done == steps_total` ∧ `verify_failures == 0` ∧ `extra_nodes == 0` ∧ `failures.is_empty()` | **100% exacto** | `confirm` automático: `verified_rev = revision`. **No se edita nada.** |
| `steps_done == steps_total` ∧ `verify_failures == 0` ∧ (`extra_nodes > 0` ∨ `failures` no vacío) | **sirvió, con roces** | Se pide al agente `revise` con `reason` y las observaciones/avoid del roce. |
| `steps_failed > 0` ∨ `verify_failures > 0` ∨ `steps_done < steps_total` | **no sirvió** | Se pide `revise` obligatorio (o `deprecate` si el workflow ya no aplica). |

El `confirm` automático es la pieza clave: **el caso feliz no gasta ni una llamada al LLM ni
una edición**. El workflow queda marcado `verified_rev == revision` y la próxima vez el
preflight lo muestra como `verificado`.

### 4.3 Nudge de cierre (solo cuando hay algo que decir)

Se reemplaza el texto actual de `daemon.rs:2182-2197` (que hoy empuja `optimize` incluso
cuando todo fue bien) por:

- **100% exacto** → nada. El `confirm` ya se aplicó en silencio. El mensaje final del agente
  no menciona workflows.
- **sirvió con roces** →

```
[workflow review] El workflow '<title>' (id=..., rev=R) se ejecutó completo pero hubo roces:
- nodos extra: <títulos>
- fallos: <failures_summary>
Llama `workflow(action="revise", id="...", reason="...", add_observations=[...], add_avoid=[...])`
con lo aprendido. No cambies los pasos si no hicieron falta.
```

- **no sirvió** →

```
[workflow review] El workflow '<title>' (id=..., rev=R) NO sirvió: <pasos fallidos / verify fallidos>.
Llama `workflow(action="revise", id="...", reason="...", steps=[...])` con la secuencia corregida,
o `workflow(action="deprecate", id="...", reason="...")` si ya no aplica.
```

Tope: 1 nudge por turno (el `MAX_COMPLETION_AUDIT_NUDGES` actual se mantiene para el resto).

### 4.4 `revise` vs `confirm` — invariantes

- `confirm` **solo** toca `verified_rev` y `last_verified_at`. Nunca `steps`, `observations`,
  `avoid`, `trigger` ni `title`. Si el agente intenta pasar campos de edición a `confirm`, se
  rechaza con error explícito.
- `revise` **siempre** incrementa `revision` y **nunca** toca `verified_rev` (queda
  `verified_rev < revision` → el preflight lo muestra como "sin verificar" hasta el próximo
  `confirm`).
- `revise` exige `reason` no vacío y lo guarda en `workflow_last_change`.
- `deprecate` pone `status = "deprecated"` y `deprecated = true`; el preflight lo excluye
  (hoy solo se filtra por el substring `[OBSOLETO]` en el título, `engine.rs:1791`).

### 4.5 Puntos de código

| Cambio | Archivo |
|---|---|
| `confirm_workflow(id)` (sustituye `record_workflow_run`) | `crates/kaede-memory/src/workflow.rs:634` |
| `revise_workflow` (ex `optimize_workflow`, sin `increment_runs`) | `crates/kaede-memory/src/workflow.rs:467` |
| `deprecate_workflow` (nuevo) | `crates/kaede-memory/src/workflow.rs` |
| Veredicto determinista + nudge | `crates/kaede-agentd/src/daemon.rs:2100-2215` |
| Eliminar auto-incremento de runs | `crates/kaede-agentd/src/daemon.rs:2740-2748` |
| `auto_learn` no crea workflows sin `trigger` ni con <3 pasos, y usa `scope=project` | `crates/kaede-agentd/src/daemon.rs:3397-3442` |

---

## 5. Presupuesto de tokens y migración

### 5.1 Presupuesto (por turno)

| Concepto | Hoy | v2 |
|---|---|---|
| Preflight de workflows | cuerpo completo de hasta 2 workflows (`WORKFLOW_FULL_SCORE = 0.30`, `preflight_max_chars = 1800`) → 400-1800 tokens, **siempre**, aunque no se use | 3 cabeceras de ~20 tokens → ~60 tokens, y 0 si no hay candidatos |
| `<kaede_workflow_directive>` genérico | ~90 tokens en cada turno con memoria | eliminado (solo aparece si hay candidatos) |
| Cuerpo del workflow | ya pagado en el preflight | solo con `get`/`apply` (~300-600 tokens), una vez |
| Gate de planificación | no existe | 1 llamada extra (~40 tokens) en turnos con plan nuevo ≥3 nodos |
| Cierre | nudge `optimize` casi siempre | 0 tokens en el caso 100% exacto; ~120 tokens solo si hubo roces o fallo |

Neto: el turno típico **sin** workflow relevante pasa de ~500-1900 tokens de contexto de
workflows a ~0. El turno **con** workflow relevante paga ~60 (cabeceras) + ~40 (gate) +
~400 (cuerpo) ≈ 500, pero ahorra las llamadas de investigación que el workflow evita.

### 5.2 Migración por fases

**Fase 0 — Higiene (sin cambios de esquema, 1 PR)**
1. Quitar el tag `"workflow"` auto-añadido (`workflow.rs:394-396`) y limpiar el tag de los
   nodos existentes (scroll + `set_payload`).
2. `tag_overlap` y `keyword_overlap` por tokens normalizados (`engine.rs:1799-1822`).
3. Eliminar el auto-incremento de `runs` (`daemon.rs:2740-2748`).
4. `auto_learn`: exigir `trigger` no vacío y ≥3 pasos; `scope = project` cuando haya proyecto.
5. Filtrar `status = "deprecated"` en `workflow_preflight_passes` (además del substring).
   → Mata el falso positivo y el ruido sin tocar el esquema.

**Fase 1 — Descriptor y cabeceras (esquema compatible)**
1. Vectorizar `title + trigger + step_titles` en lugar del cuerpo (`workflow.rs:438-441`).
2. `WorkflowMatch` gana `trigger`, `verified_rev`, `last_verified_at`; `text` vacío en
   `find`/preflight.
3. `render` deja de abrir cuerpo para `kind="workflow"` (`engine.rs:1679-1682`).
4. Nueva acción `get`. Re-vectorizar los workflows existentes (script de migración: scroll
   de todos los `kind="workflow"`, reconstruir descriptor, `upsert` con el mismo point_id).
   → El preflight pasa a costar ~60 tokens.

**Fase 2 — Gate de planificación y `apply`**
1. Flag `workflow_consulted_this_turn` / `workflow_applied_this_turn` en `TurnProgressMonitor`.
2. Interceptar `update_steps(set)` en `AgentCallbacks::update_steps`.
3. Acción `apply` + `active_workflow` en la sesión + mapeo `step_index → node_id`.
   → La reutilización deja de depender del embedding.

**Fase 3 — Checks y verificación**
1. `WorkflowStep { text, check, verify }` + `Verify` enum + parseo legacy.
2. Módulo `verify.rs` y hook en el cierre de paso.
3. `save`/`revise` validan `verify`.
   → Cumplimiento garantizado en los pasos con `verify`.

**Fase 4 — Ciclo de evaluación**
1. `confirm` / `revise` / `deprecate` (retirar `record_run` y `optimize`).
2. Veredicto determinista + nudges nuevos en `daemon.rs:2100-2215`.
   → El caso feliz no gasta LLM ni edita.

Cada fase es desplegable por separado y deja el sistema funcionando. Fase 0 y 1 son las que
más ahorran; Fase 2 y 3 son las que dan la garantía; Fase 4 cierra el ciclo.

### 5.3 Riesgos

- **Re-vectorización**: si el descriptor es demasiado corto, el recall pierde precisión.
  Mitigación: incluir los títulos de los pasos (no solo title+trigger) y validar con los
  workflows reales antes de borrar los vectores viejos (migración con copia de respaldo de
  payloads).
- **Gate demasiado agresivo**: bloquear `update_steps(set)` puede irritar en tareas triviales.
  Mitigación: umbral ≥3 nodos accionables y escape con `workflow(action="none")`.
- **`verify` con efectos secundarios**: `BashExit0` ejecuta comandos. Mitigación: sin `sudo`,
  timeout 30 s, y solo comandos declarados por el propio agente en workflows que él creó.
- **Workflows legacy sin `trigger`**: quedan `verified_rev = 0` y no se ofrecen hasta que se
  revisen; se listan con `workflow(action="list", needs_review=true)`.

---

## 6. ¿Colección aparte o la misma de recuerdos? — decisión

Pregunta: ¿conviene un espacio de memoria separado para workflows, o se quedan en la
colección de recuerdos? Y si se quedan, ¿conviene enlazarlos con recuerdos?

### 6.1 Lo que el motor ya hace bien (y hace innecesario separar)

Verificado en código:

- **El filtro por `kind` es del backend, no post-filtro.** `filter_to_json`
  (`backend.rs:138-140`) emite `must: {key: "kind", match: {any: [...]}}` y Qdrant lo aplica
  antes de la búsqueda vectorial. Un `recall` con `kinds=["workflow"]` **solo** recorre
  workflows: no hay contaminación de recuerdos en el top-k ni coste de filtrar después.
- **La deduplicación y el supersede ya son kind-scoped.** `find_candidates` (`engine.rs:1386`)
  filtra `kinds: vec![kind]`, y `SUPERSEDE_KINDS = ["fact","problem","decision"]`
  (`engine.rs:47`) excluye explícitamente `workflow`. Un workflow nunca puede superseder un
  recuerdo ni al revés.
- **Un solo embedder y un solo pipeline de scoring.** `recall_with_hits` (`engine.rs:640`)
  aplica los mismos bonuses de entidad, lane exacto, `order_slots` y `dual_open` a cualquier
  kind. Un espacio aparte obligaría a duplicar ese scoring (o a degradarlo) para workflows.
- **`kind` ya está indexado** como keyword (`backend.rs:226`) y `workflow` es un
  `MemoryKind` de primera clase (`types.rs:16`), con `is_complement()` que lo empareja con
  `fact/problem/decision` en `dual_open` (`engine.rs:1645`).

Conclusión de esta parte: **separar en otra colección no aporta precisión y sí cuesta**
(segundo embedder o segundo pipeline, doble invalidación de caché, doble migración, y perder
el `dual_open` que hoy permite abrir a la vez un recuerdo y un workflow complementarios).

### 6.2 Lo que sí está mal en la colección compartida (y hay que arreglar)

Tres fugas reales, todas de bajo coste de arreglo:

1. **`EntityRegistry` es global** (`entities.rs:118`). Los `entities` de un workflow entran al
   mismo registro que los de recuerdos, así que `match_query` puede devolver una entidad que
   solo existe en un workflow y disparar el bonus de entidad en un recall de recuerdos (y
   viceversa). Mitigación: registrar entidades con su kind de origen y filtrar por kind en
   `match_query`, o aceptar el ruido (es un bonus de +0.04/+0.06, no un filtro).
2. **`touch_hits` cuenta workflows** (`engine.rs:1540`): incrementa `hits` y
   `last_recalled_at` en los 5 primeros hits, incluidos workflows. Es exactamente el mismo
   error que el contador `runs` que decidimos eliminar. Mitigación: excluir `kind="workflow"`
   de `touch_hits` (o no usar `hits` como señal para workflows).
3. **`expand_graph` no filtra por kind** (`engine.rs:1496`): al expandir aristas puede traer
   un workflow a un recall de recuerdos (o al revés) sin pasar por el filtro. Mitigación:
   filtrar los nodos expandidos por `req.kinds` cuando esté presente.

Ninguna de las tres justifica una colección aparte; las tres se arreglan dentro de la
colección única.

### 6.3 Enlazar recuerdos ↔ workflows: sí, pero con dirección y límite

El grafo ya existe (`edges` / `backlinks` en el payload, `link()` en `engine.rs:1450`,
`expand_graph` en `engine.rs:1496`) y el vault ya lo usa para credenciales
(`contextual_credentials_for_hits`, `vault.rs:937`). Reutilizarlo para workflows es
coherente, pero hay que acotarlo:

**Lo que aporta (y sí conviene):**

- Un workflow puede declarar `links: ["uses:<memory_id>", "requires:<memory_id>"]` hacia
  recuerdos que son **prerrequisito o contexto estable** (p. ej. "el host es maple, el
  navegador es Vivaldi con CDP en 9222"). Al hacer `apply`, esos recuerdos se inyectan como
  notas de contexto del plan, sin que el agente tenga que buscarlos.
- Un recuerdo puede tener `backlinks` hacia el workflow que lo produjo (`derived_from`), lo
  que permite auditar de dónde salió una decisión.
- El `dual_open` ya abre recuerdo + workflow juntos cuando son complementarios; el enlace
  explícito hace que ese emparejamiento sea determinista en vez de depender del score.

**Lo que rompe (y no conviene):**

- **Enlazar el workflow a recuerdos efímeros** (estado de una sesión, "el PDF está en /tmp")
  convierte el workflow en algo que caduca. Los recuerdos enlazados deben ser **estables**
  (hechos del entorno, decisiones de arquitectura), no trazas.
- **Enlazar en ambas direcciones sin control** hace que `expand_graph` arrastre workflows a
  recalls de recuerdos y viceversa, justo la fuga del punto 6.2.3. El enlace debe ser
  **unidireccional desde el workflow** (`workflow → memory`) y expandirse solo cuando el
  recall pida workflows.
- **Enlazar credenciales por workflow** ya está resuelto por el vault
  (`linked_ids` + `find_contextual`); no hay que reinventarlo en el grafo.

**Regla propuesta:** `workflow.links` solo acepta `uses:` / `requires:` hacia recuerdos con
`kind in {fact, decision, preference, profile}` (nunca `trace`, `problem` ni otro `workflow`),
y `expand_graph` solo sigue esas aristas cuando el recall tiene `kinds` con `workflow`.

### 6.4 Decisión

**Se quedan en la misma colección (`kaede-memory`), con `kind="workflow"`, descriptor
vectorizado y cabeceras en el recall.** No se crea colección ni espacio aparte.

Razones, en orden de peso:

1. El filtro por `kind` ya es nativo del backend: separar no mejora la precisión del recall.
2. El scoring (entidades, lane exacto, `order_slots`, `dual_open`) es compartido y está
   afinado; duplicarlo para workflows sería peor, no mejor.
3. El supersede y la dedup ya están aislados por kind: no hay riesgo de que un workflow
   pise un recuerdo.
4. El coste de separar (segundo pipeline, doble caché, doble migración, perder el
   `dual_open`) supera cualquier ganancia.
5. Lo que sí hay que arreglar son las tres fugas de 6.2 (registro de entidades, `touch_hits`,
   `expand_graph`) y acotar el enlace de 6.3 — todo dentro de la colección única.

Esta decisión se integra en la Fase 0 (fugas) y la Fase 1 (descriptor) del plan de
migración de §5.2.
