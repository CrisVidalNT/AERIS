"use strict";

const $ = id => document.getElementById(id);
const estilo = getComputedStyle(document.documentElement);
const cor = nome => estilo.getPropertyValue(nome).trim();

const NOMES = ["Cenário 1", "Cenário 2", "Cenário 3"];
const CORES = ["--vinho", "--azul", "--verde"].map(cor);
const TRACOS = [[], [8, 4], [2, 4]];
const HORAS = Array.from({ length: 24 }, (_, hora) =>
  `${String(hora).padStart(2, "0")}h`
);
const formato = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 2 });
const formatoCondicao = new Intl.NumberFormat("pt-BR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2
});

const EXEMPLO = "Gere três cenários para 18 °C e vento de 2 m/s.";

let modelo;
let grafico;
let ultimaSimulacao = null;

function normal() {
  const u = 1 - Math.random();
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function sortearLatentes() {
  return NOMES.map(() => Array.from({ length: modelo.n_latente }, normal));
}

function camadaDensa(entrada, pesos, vieses) {
  return vieses.map((vies, coluna) =>
    entrada.reduce((total, valor, linha) => total + valor * pesos[linha][coluna], vies)
  );
}

function simular(temperatura, vento, latentes = sortearLatentes()) {
  if (!Number.isFinite(temperatura) || !Number.isFinite(vento) || vento < 0) {
    throw new Error("Informe uma temperatura e um vento de 0 m/s ou mais.");
  }

  const clima = [temperatura, vento].map((valor, i) =>
    (valor - modelo.media_clima[i]) / modelo.escala_clima[i]
  );

  const curvas = latentes.map(z => {
    const oculta = camadaDensa([...z, ...clima], modelo.W_dec, modelo.b_dec)
      .map(Math.tanh);

    return camadaDensa(oculta, modelo.W_saida, modelo.b_saida)
      .map(valor => Math.max(0, Math.expm1(valor * modelo.escala_pm25 + modelo.media_pm25)));
  });

  if (curvas.some(curva => curva.some(valor => !Number.isFinite(valor)))) {
    throw new Error("Experimente outros valores de temperatura e vento.");
  }

  return { temperatura, vento, latentes, curvas };
}

function descrever(simulacao) {
  return `${formato.format(simulacao.temperatura)} °C · Vento de ${formato.format(simulacao.vento)} m/s`;
}

function encontrarPico(curva) {
  const valor = Math.max(...curva);
  return { valor, hora: HORAS[curva.indexOf(valor)] };
}

function atualizarGrafico(curvas) {
  if (grafico) {
    grafico.data.datasets.forEach((serie, i) => { serie.data = curvas[i]; });
    grafico.update();
    return;
  }

  grafico = new Chart($("curvas"), {
    type: "line",
    data: {
      labels: HORAS,
      datasets: NOMES.map((nome, i) => ({
        label: nome,
        data: curvas[i],
        borderColor: CORES[i],
        backgroundColor: CORES[i],
        borderDash: TRACOS[i],
        borderWidth: 2.5,
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 360 },
      locale: "pt-BR",
      color: cor("--apoio"),
      interaction: { mode: "index", intersect: false },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            autoSkip: false,
            minRotation: 0,
            maxRotation: 0,
            color: cor("--tinta"),
            font: { size: 11 },
            callback: function(valor, indice) {
              return indice % 3 === 0
                ? this.getLabelForValue(valor)
                : "";
            }
          },
          title: { display: true, text: "Hora do dia" },
        },
        y: {
          beginAtZero: true,
          grid: { color: cor("--linha") },
          ticks: {
            maxTicksLimit: 6,
            color: cor("--tinta"),
            font: { size: 11 }
          },
          title: { display: true, text: "PM2,5 (µg/m³)" },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: cor("--tinta"),
          callbacks: {
            label: item => `${item.dataset.label} · ${formato.format(item.parsed.y)} µg/m³`,
          },
        },
      },
    },
  });
}

function linhaTabela(valores, tag = "td") {
  const linha = document.createElement("tr");

  for (const valor of valores) {
    const celula = document.createElement(tag);
    celula.textContent = valor;
    if (tag === "th") celula.scope = "col";
    linha.append(celula);
  }

  return linha;
}

function renderizar(atual, base = null) {
  atualizarGrafico(atual.curvas);
  $("condicoes-atuais").textContent = descrever(atual);
  $("condicoes-atuais").hidden = true;

  $("valor-temperatura").textContent =
    `${formatoCondicao.format(atual.temperatura)} \u00b0C`;

  $("valor-vento").textContent =
    `Vento de ${formatoCondicao.format(atual.vento)} m/s`;

  $("chip-temperatura").hidden = false;
  $("chip-vento").hidden = false;

  $("temperatura").value = atual.temperatura;
  $("vento").value = atual.vento;

  document.querySelector(".resultados-grid")
    .classList.toggle("comparacao", Boolean(base));
  $("titulo-picos").textContent = base ? "Comparação de picos" : "Picos por cenário";
  $("base-comparacao").hidden = !base;
  $("base-comparacao").textContent = base ? `Rodada anterior · ${descrever(base)}` : "";

  const colunas = base
    ? ["Cenário", "Pico anterior", "Hora anterior", "Novo pico", "Nova hora", "Δ pico (µg/m³)"]
    : ["Cenário", "Pico (µg/m³)", "Hora do pico"];

  const linhas = atual.curvas.map((curva, i) => {
    const novo = encontrarPico(curva);
    if (!base) return linhaTabela([NOMES[i], formato.format(novo.valor), novo.hora]);

    const anterior = encontrarPico(base.curvas[i]);
    return linhaTabela([
      NOMES[i],
      formato.format(anterior.valor),
      anterior.hora,
      formato.format(novo.valor),
      novo.hora,
      formato.format(novo.valor - anterior.valor),
    ]);
  });

  const tabela = $("tabela-picos");
  tabela.tHead.replaceChildren(linhaTabela(colunas, "th"));
  tabela.tBodies[0].replaceChildren(...linhas);
  ultimaSimulacao = atual;
  atualizarVisao(atual);
  if (base) exibirComparacao(base, atual);
  else if (comparisonBase) {
    comparisonBase = null;
    if (comparisonChart) { comparisonChart.destroy(); comparisonChart = null; }
    $("compare-empty").hidden = false;
    $("compare-content").hidden = true;
    $("compare-caption").textContent = "Gere uma comparação para visualizar os resultados.";
  }
}

function lerCondicoes(texto) {
  const numero = String.raw`(?<![\d.,+\-])([+-]?\d+(?:[.,]\d+)?)`;
  const padroes = {
    temperatura: numero + String.raw`\s*(?:°\s*C|graus(?:\s+Celsius)?)\b`,
    vento: numero + String.raw`\s*m\s*/\s*s\b`,
  };

  const condicoes = {};
  for (const [nome, padrao] of Object.entries(padroes)) {
    const valores = [...texto.replaceAll("−", "-").matchAll(new RegExp(padrao, "gi"))];

    if (valores.length > 1) {
      throw new Error("Envie um valor de cada condição por mensagem.");
    }
    if (valores.length) condicoes[nome] = Number(valores[0][1].replace(",", "."));
  }

  return condicoes;
}

function simularPedido(condicoes, anterior) {
  if (Object.keys(condicoes).length === 2) {
    return { atual: simular(condicoes.temperatura, condicoes.vento), base: null };
  }

  if (!anterior) throw new Error(EXEMPLO);

  const atual = simular(
    condicoes.temperatura ?? anterior.temperatura,
    condicoes.vento ?? anterior.vento,
    anterior.latentes
  );

  return { atual, base: anterior };
}

function adicionarMensagem(papel, texto) {
  const item = document.createElement("li");
  item.className = `mensagem ${papel}`;

  const autor = document.createElement("strong");
  autor.textContent = papel === "usuario" ? "Você" : "AERIS";

  const conteudo = document.createElement("p");
  conteudo.textContent = texto;

  item.append(autor, conteudo);
  $("historico").append(item);
  $("historico").scrollTop = $("historico").scrollHeight;
}

function avisar(texto = "") {
  $("erro").textContent = texto;
  $("erro").hidden = !texto;
}

for (const botao of document.querySelectorAll("[data-modo]")) {
  botao.addEventListener("click", () => {
    for (const opcao of document.querySelectorAll("[data-modo]")) {
      const ativo = opcao === botao;
      opcao.setAttribute("aria-pressed", String(ativo));
      $(`painel-${opcao.dataset.modo}`).hidden = !ativo;
    }
  });
}

$("form-simulacao").addEventListener("submit", evento => {
  evento.preventDefault();
  avisar();

  try {
    renderizar(simular($("temperatura").valueAsNumber, $("vento").valueAsNumber));
  } catch (erro) {
    avisar(erro.message);
  }
});


// CHAT INTEGRADO — AERIS 2.0

$("form-chat").addEventListener("submit", async evento => {

  evento.preventDefault();

  const texto = $("pergunta").value.trim();

  if (!texto) return;

  avisar();
  adicionarMensagem("usuario", texto);
  $("pergunta").value = "";

  const botao = $("form-chat").querySelector(
    'button[type="submit"]'
  );

  botao.disabled = true;

  try {

    const condicoes = lerCondicoes(texto);

    // 1. Pedidos de simulacao: CVAE original

    if (Object.keys(condicoes).length) {

      const { atual, base } = simularPedido(
        condicoes,
        ultimaSimulacao
      );

      renderizar(atual, base);

      const resposta = base
        ? `Comparei ${descrever(base)} com ${descrever(atual)} usando os mesmos sorteios. A tabela mostra os picos e os horários.`
        : `Gerei três curvas para ${descrever(atual)}.`;

      adicionarMensagem("aeris", resposta);

      console.info("Método: CVAE");

      return;
    }

    // 2. Consultar resultados reais da simulacao

    const consultaPico =
      /\b(qual|maior|menor|quando|hor[aá]rio)\b/i.test(texto)
      && /\bpicos?\b/i.test(texto)
      && !/\bmenor\b/i.test(texto);

    if (ultimaSimulacao && consultaPico) {

      const picos = ultimaSimulacao.curvas.map(
        encontrarPico
      );

      const valores = picos.map(pico => pico.valor);

      const indice = valores.indexOf(
        Math.max(...valores)
      );

      const pico = picos[indice];

      adicionarMensagem(
        "aeris",
        `${NOMES[indice]} teve o maior pico simulado, ${formato.format(pico.valor)} µg/m³ às ${pico.hora}.`
      );

      console.info("Método: consulta ao CVAE");

      return;
    }

    // 3. Perguntas conceituais: API Python

    const requisicao = await fetch("/api/chat", {

      method: "POST",

      headers: {
        "Content-Type": "application/json"
      },

      body: JSON.stringify({
        pergunta: texto
      })

    });

    if (!requisicao.ok) {
      throw new Error(
        "Não foi possível consultar o chat da AERIS."
      );
    }

    const dados = await requisicao.json();

    adicionarMensagem("aeris", dados.resposta);

    console.info("Método:", dados.metodo);

  } catch (erro) {

    adicionarMensagem("aeris", erro.message);

  } finally {

    botao.disabled = false;
    $("pergunta").focus();

  }

});

async function iniciar() {
  try {
    if (location.protocol === "file:") {
      throw new Error("Abra a AERIS pelo servidor local do passo 6.");
    }
    if (typeof Chart !== "function") {
      throw new Error("Salve chart.umd.min.js dentro de frontend/assets.");
    }

    const resposta = await fetch("./modelo.json", { cache: "no-store" });
    if (!resposta.ok) {
      throw new Error("Gere frontend/modelo.json com o comando do passo 2.");
    }

    modelo = await resposta.json();
    $("estacao").textContent = modelo.estacao;
    $("temperatura").value = 18;
    $("vento").value = 2;

    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    renderizar(simular($("temperatura").valueAsNumber, $("vento").valueAsNumber));

    document.querySelectorAll("fieldset").forEach(campo => { campo.disabled = false; });
    $("estado").textContent = "Modelo carregado";
    $("estado").dataset.pronto = "sim";
  } catch (erro) {
    $("estado").textContent = "Modelo indisponível";
    avisar(erro.message);
  }
}

// Navigation and derived visualizations (no changes to model math).
let comparisonChart = null;
let comparisonBase = null;
function atualizarVisao(atual) {
  const picos = atual.curvas.map(encontrarPico);
  const maior = Math.max(...picos.map(p => p.valor));
  const idx = picos.findIndex(p => p.valor === maior);
  const medias = HORAS.map((_, i) => atual.curvas.reduce((a, c) => a + c[i], 0) / atual.curvas.length);
  const media = medias.reduce((a,b) => a+b,0) / medias.length;
  function metrica(id, valor) {
    const el = $(id); el.textContent = formato.format(valor);
    const unidade = document.createElement("small"); unidade.textContent = "µg/m³"; el.append(unidade);
  }
  metrica("overview-peak", maior); metrica("overview-mean", media);
  $("overview-peak-meta").textContent = `${NOMES[idx]} · ${picos[idx].hora}`;
  $("overview-condition").textContent = descrever(atual);
  const max = Math.max(1,...medias);
  $("spark-path").setAttribute("d", medias.map((v,i) => `${i ? "L" : "M"}${4 + 272*i/23},${60 - 55*v/max}`).join(" "));
  $("compare-base").textContent = `Referência: ${descrever(atual)}`;
  $("compare-temp").value = atual.temperatura;
  $("compare-wind").value = atual.vento;
}
function exibirComparacao(base, atual) {
  comparisonBase = base;
  $("compare-empty").hidden = true;
  $("compare-content").hidden = false;
  $("compare-caption").textContent = `${descrever(base)} → ${descrever(atual)}`;
  const linhas = atual.curvas.map((c,i) => {
    const a = encontrarPico(base.curvas[i]), b = encontrarPico(c);
    return linhaTabela([NOMES[i], formato.format(a.valor), a.hora, formato.format(b.valor), b.hora, formato.format(b.valor-a.valor)]);
  });
  $("compare-table").tHead.replaceChildren(linhaTabela(["Cenário","Pico anterior","Hora","Novo pico","Hora","Δ (µg/m³)"],"th"));
  $("compare-table").tBodies[0].replaceChildren(...linhas);
  if (comparisonChart) comparisonChart.destroy();
  comparisonChart = new Chart($("compare-chart"), {
    type: "line", data: {labels: HORAS, datasets: [base,atual].flatMap((sim,j) => sim.curvas.map((c,i) => ({label: `${NOMES[i]} · ${j ? "novo" : "referência"}`,data:c,borderColor:CORES[i],borderDash:j?[]:[5,5],borderWidth:j?2:1.5,pointRadius:0,tension:0})))},
    options: {responsive:true,maintainAspectRatio:false,animation:matchMedia("(prefers-reduced-motion: reduce)").matches?false:{duration:350},interaction:{mode:"index",intersect:false},scales:{x:{grid:{display:false},ticks:{maxTicksLimit:8}},y:{beginAtZero:true,grid:{color:cor("--linha")},title:{display:true,text:"PM2,5 (µg/m³)"}}},plugins:{legend:{display:true,labels:{boxWidth:18,font:{size:10}}}}}
  });
}
$("form-compare").addEventListener("submit", e => {
  e.preventDefault(); avisar();
  try {
    if (!ultimaSimulacao) throw new Error("Gere uma simulação primeiro.");
    const base = ultimaSimulacao;
    const atual = simular($("compare-temp").valueAsNumber, $("compare-wind").valueAsNumber, base.latentes);
    renderizar(atual, base);
  } catch(e) { avisar(e.message); }
});
const paginas = {inicio:"Visão geral",simulacao:"Simulação ambiental",analise:"Análise de cenários","geracao-textual":"Converse com a AERIS",sobre:"Sobre a AERIS"};
function mostrarPagina() {
  const hash = location.hash.slice(1);
  const id = Object.hasOwn(paginas, hash) ? hash : "inicio";
  document.querySelectorAll("[data-page]").forEach(el => {el.hidden = el.id !== id;});
  document.querySelectorAll(".nav-link").forEach(link => {
    const ativo = link.dataset.view === id;
    link.classList.toggle("ativo", ativo);
    if (ativo) link.setAttribute("aria-current","page"); else link.removeAttribute("aria-current");
  });
  $("page-name").textContent = paginas[id];
  document.body.classList.remove("mobile-menu");
  $("menu-toggle").setAttribute("aria-expanded",String(!matchMedia("(max-width:850px)").matches && !document.body.classList.contains("sidebar-collapsed")));
  window.scrollTo(0,0);
  requestAnimationFrame(() => { if(id === "simulacao" && grafico) grafico.resize(); if(id === "analise" && comparisonChart) comparisonChart.resize(); });
}
$("menu-toggle").addEventListener("click", () => {
  const mobile = matchMedia("(max-width:850px)").matches;
  const cls = mobile ? "mobile-menu" : "sidebar-collapsed";
  const on = document.body.classList.toggle(cls);
  $("menu-toggle").setAttribute("aria-expanded",String(mobile ? on : !on));
  setTimeout(() => {if(grafico && !$("simulacao").hidden) grafico.resize(); if(comparisonChart && !$("analise").hidden) comparisonChart.resize();},250);
});
window.addEventListener("hashchange", mostrarPagina);
mostrarPagina();
iniciar();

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
        const boasVindas = document.getElementById("chat-welcome");
        const reset = document.getElementById("new-chat");
        const contador = document.getElementById("char-count");
        const contar = () => { contador.textContent = `${campo.value.length}/500`; };
        campo.addEventListener("input", contar);
        document.querySelectorAll("[data-prompt]").forEach(b => b.addEventListener("click", () => {
            if (processando) return;
            campo.value = b.dataset.prompt; contar(); formulario.requestSubmit();
        }));
        reset.addEventListener("click", () => {
            if (processando) return;
            mensagens.replaceChildren(boasVindas); boasVindas.hidden = false;
            campo.value = ""; contar(); campo.focus();
        });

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
            boasVindas.hidden = true;
            reset.disabled = true;

            adicionarMensagem("Você", pergunta, "gen-usuario");

            campo.value = ""; contar();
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
                reset.disabled = false;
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
