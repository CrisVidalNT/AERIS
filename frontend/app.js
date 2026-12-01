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
      animation: false,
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
            font: { size: 13 },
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
            font: { size: 13 }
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

// Navegacao da interface

document.querySelectorAll(".nav-link").forEach(link => {

  link.addEventListener("click", () => {

    document.querySelectorAll(".nav-link").forEach(item => {
      item.classList.remove("ativo");
      item.removeAttribute("aria-current");
    });

    link.classList.add("ativo");
    link.setAttribute("aria-current", "location");

    const destino = document.querySelector(
      link.getAttribute("href")
    );

    if (destino && destino.tagName === "DETAILS") {
      destino.open = true;
    }

  });

});

iniciar();