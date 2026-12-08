from pathlib import Path
import re

RAIZ = Path(__file__).resolve().parents[1]
FRONTEND = RAIZ / "frontend"

HTML = FRONTEND / "index.html"
CSS = FRONTEND / "styles.css"
JS = FRONTEND / "app.js"

html = HTML.read_text(encoding="utf-8-sig")
css = CSS.read_text(encoding="utf-8-sig")
js = JS.read_text(encoding="utf-8-sig")

marcador = "AERIS: GERACAO TEXTUAL V05"

if any(marcador in t for t in [html, css, js]):
    raise RuntimeError("Integracao ja existente. Verifique os arquivos.")

# =====================================
# 1. NOVA SECAO DA INTERFACE
# =====================================

secao = """
<!-- AERIS: GERACAO TEXTUAL V05 -->
<section class="cartao aeris-geracao" id="geracao-textual">

    <header class="gen-cabecalho">
        <h2>Geração textual</h2>

        <p>
            Converse com a AERIS sobre qualidade do ar,
            química atmosférica, meteorologia
            e inteligência artificial.
        </p>
    </header>

    <div class="gen-mensagens"
         id="gen-mensagens"
         role="log"
         aria-live="polite">

        <div class="gen-mensagem gen-aeris">
            <strong>AERIS</strong>
            <p>Olá! O que você gostaria de aprender hoje?</p>
        </div>

    </div>

    <form id="gen-formulario" class="gen-formulario">

        <label for="gen-pergunta">
            Sua pergunta
        </label>

        <div class="gen-entrada">

            <textarea
                id="gen-pergunta"
                rows="2"
                maxlength="500"
                placeholder="Ex.: Como se forma o material particulado secundário?"
                required
            ></textarea>

            <button type="submit" id="gen-enviar">
                Enviar
            </button>

        </div>

        <small id="gen-estado" role="status"></small>

    </form>

    <p class="gen-aviso">
        Modelo experimental especializado.
        As respostas podem conter imprecisões.
    </p>

</section>

"""

padrao = (
    r"<!--\s*LABORATORIO TRANSFORMER\s*-->"
    r"\s*<details\b"
    r"(?=[^>]*id=[\"']laboratorio-transformer[\"'])"
    r"[^>]*>.*?</details>"
    r"\s*(?=<!--\s*SOBRE A AERIS\s*-->)"
)

html_novo, quantidade = re.subn(
    padrao,
    lambda _: secao,
    html,
    flags=re.DOTALL
)

assert quantidade == 1, (
    "Secao original nao localizada de forma unica."
)

# Atualiza somente o link do laboratorio.

def atualizar_link(match):

    trecho = match.group(0)

    trecho = trecho.replace(
        "#laboratorio-transformer",
        "#geracao-textual"
    )

    trecho = re.sub(
        r"Laborat[oó]rio(?:\s+Transformer)?",
        "Geração textual",
        trecho,
        flags=re.IGNORECASE
    )

    return trecho

html_novo, quantidade = re.subn(
    r'<a\b[^>]*href=["\']#laboratorio-transformer["\'][^>]*>.*?</a>',
    atualizar_link,
    html_novo,
    flags=re.DOTALL
)

assert quantidade == 1, (
    "Link de navegacao nao localizado."
)

# =====================================
# 2. ESTILOS ISOLADOS
# =====================================

css_novo = css + """

/* AERIS: GERACAO TEXTUAL V05 */

.aeris-geracao .gen-cabecalho {
    margin-bottom: 1.25rem;
}

.aeris-geracao .gen-mensagens {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    min-height: 200px;
    max-height: 420px;
    overflow-y: auto;
    padding: 1rem;
    border: 1px solid rgba(128, 128, 128, .25);
    border-radius: 12px;
}

.aeris-geracao .gen-mensagem {
    max-width: 90%;
    padding: .85rem 1rem;
    border: 1px solid rgba(128, 128, 128, .18);
    border-radius: 12px;
    overflow-wrap: anywhere;
}

.aeris-geracao .gen-mensagem p {
    margin: .4rem 0 0;
    white-space: pre-wrap;
    line-height: 1.6;
}

.aeris-geracao .gen-aeris {
    align-self: flex-start;
    background: rgba(128, 128, 128, .06);
}

.aeris-geracao .gen-usuario {
    align-self: flex-end;
    background: rgba(128, 128, 128, .12);
}

.aeris-geracao .gen-formulario {
    margin-top: 1rem;
}

.aeris-geracao .gen-entrada {
    display: flex;
    align-items: stretch;
    gap: .75rem;
    margin-top: .5rem;
}

.aeris-geracao textarea {
    flex: 1;
    min-width: 0;
    font: inherit;
    color: inherit;
    background: transparent;
    padding: .8rem;
    border: 1px solid rgba(128, 128, 128, .4);
    border-radius: 10px;
    resize: vertical;
}

.aeris-geracao button {
    padding: .75rem 1.25rem;
    cursor: pointer;
    border-radius: 10px;
}

.aeris-geracao button:disabled {
    opacity: .6;
    cursor: wait;
}

.aeris-geracao #gen-estado,
.aeris-geracao .gen-aviso {
    display: block;
    margin-top: .75rem;
    font-size: .8rem;
    opacity: .75;
}

@media (max-width: 600px) {

    .aeris-geracao .gen-entrada {
        flex-direction: column;
    }

    .aeris-geracao .gen-mensagem {
        max-width: 100%;
    }
}
"""

# =====================================
# 3. COMUNICACAO COM A API
# =====================================

js_novo = js + """

// AERIS: GERACAO TEXTUAL V05

(function () {

    function inicializarGeracao() {

        const formulario = document.getElementById("gen-formulario");
        const campo = document.getElementById("gen-pergunta");
        const botao = document.getElementById("gen-enviar");
        const mensagens = document.getElementById("gen-mensagens");
        const estado = document.getElementById("gen-estado");

        if (!formulario || !campo || !botao || !mensagens || !estado) {
            return;
        }

        let processando = false;

        function adicionarMensagem(autor, texto, tipo) {

            const mensagem = document.createElement("div");
            mensagem.className = "gen-mensagem " + tipo;

            const titulo = document.createElement("strong");
            titulo.textContent = autor;

            const conteudo = document.createElement("p");
            conteudo.textContent = texto;

            mensagem.append(titulo, conteudo);
            mensagens.appendChild(mensagem);

            mensagens.scrollTop = mensagens.scrollHeight;
        }

        formulario.addEventListener("submit", async function (event) {

            event.preventDefault();

            if (processando) return;

            const pergunta = campo.value.trim();

            if (!pergunta) return;

            processando = true;

            adicionarMensagem("Você", pergunta, "gen-usuario");

            campo.value = "";
            campo.disabled = true;
            botao.disabled = true;
            estado.textContent = "AERIS está processando sua pergunta...";

            try {

                const resposta = await fetch("/api/gerar", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ pergunta })
                });

                if (!resposta.ok) {
                    throw new Error("API indisponível");
                }

                const dados = await resposta.json();

                if (typeof dados.resposta !== "string") {
                    throw new Error("Resposta inválida");
                }

                adicionarMensagem(
                    "AERIS",
                    dados.resposta,
                    "gen-aeris"
                );

            } catch (erro) {

                adicionarMensagem(
                    "Sistema",
                    "Não foi possível processar sua pergunta. Tente novamente.",
                    "gen-aeris"
                );

            } finally {

                processando = false;
                campo.disabled = false;
                botao.disabled = false;
                estado.textContent = "";
                campo.focus();
            }
        });

        campo.addEventListener("keydown", function (event) {

            if (event.key === "Enter" &&
                !event.shiftKey &&
                !event.isComposing) {

                event.preventDefault();
                formulario.requestSubmit();
            }
        });
    }

    if (document.readyState === "loading") {

        document.addEventListener(
            "DOMContentLoaded",
            inicializarGeracao
        );

    } else {

        inicializarGeracao();
    }

})();
"""

# =====================================
# 4. VERIFICACOES ANTES DE GRAVAR
# =====================================

for identificador in [
    "gen-formulario",
    "gen-pergunta",
    "gen-enviar",
    "gen-mensagens",
    "gen-estado"
]:

    assert html_novo.count(
        f'id="{identificador}"'
    ) == 1

assert 'href="#geracao-textual"' in html_novo

HTML.write_text(html_novo, encoding="utf-8")
CSS.write_text(css_novo, encoding="utf-8")
JS.write_text(js_novo, encoding="utf-8")

print("Laboratorio substituido pela geracao textual.")
print("Navegacao atualizada.")
print("CSS isolado da interface original.")
print("Comunicacao com /api/gerar configurada.")
print("INTEGRACAO CONCLUIDA.")
