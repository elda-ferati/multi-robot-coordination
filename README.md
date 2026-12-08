# AI-Powered Multi-Robot Coordination in Dynamic Environments

Projekt për lëndën **Design and Analysis of Algorithms**. Sistemi simulon një flotë robotësh që marrin dhe dorëzojnë porosi në një magazinë ku detyrat dhe pengesat ndryshojnë gjatë ekzekutimit. GUI-ja Tkinter lejon krahasimin e strategjive të caktimit të detyrave dhe të planifikimit të lëvizjes.

**Rezultati kryesor.** Event-Triggered Cooperative A* origjinal uli kohën mesatare CPU me **47.9%** ndaj bazës në **500 çifte** skenarësh standardë. Varianti **Robust** u vlerësua veçmas në **8 skenarë standardë**, **10 skenarë të rinj stresi** dhe përsëritje historike.

![Koha mesatare CPU për dy eksperimente standarde të ndara](docs/images/cpu-standard.svg)

## Përmbajtja

1. [Hyrje në koordinimin e robotëve](#hyrje)
2. [Përkufizimi i problemit dhe objektivat](#problemi)
3. [Formulimi matematikor](#modeli)
4. [Magazina dhe modeli i simulimit](#magazina)
5. [Arkitektura e sistemit](#arkitektura)
6. [Algoritmet dhe projektimi](#algoritmet)
7. [Analiza matematikore dhe kompleksiteti](#kompleksiteti)
8. [Implementimi dhe teknologjitë](#teknologjia)
9. [Metodologjia eksperimentale](#metodologjia)
10. [Rezultatet standarde](#standard)
11. [Kongjestioni dhe testet e stresit](#stresi)
12. [Trajnimi dhe vlerësimi MARL](#marl)
13. [Analiza krahasuese dhe diskutimi](#diskutimi)
14. [Kufizimet dhe përmirësimet e ardhshme](#kufizimet)
15. [Instalimi dhe ekzekutimi](#instalimi)
16. [Udhëzues demonstrimi](#demo)
17. [Struktura e repository-t](#struktura)
18. [Referencat](#referencat)

- [Submission Manifest](#submission-manifest)

<a name="hyrje"></a>

## 1. Hyrje në koordinimin e robotëve

Robotët ndajnë korridore dhe stacione. Edhe kur secili ka një rrugë të shkurtër, zgjedhjet e pavarura mund të bllokojnë daljen e një korridori ose të prodhojnë lëvizje ciklike. Projekti ndan **caktimin e detyrave** nga **planifikimi i rrugëve**, duke lejuar krahasimin e secilës shtresë.

<a name="problemi"></a>

## 2. Përkufizimi i problemit dhe objektivat

Për çdo detyrë të publikuar kërkohet një robot që shkon në pikën e marrjes dhe më pas në pikën e dorëzimit. Objektivi praktik është të përfundojnë sa më shumë detyra brenda kufirit të simulimit, duke ruajtur sigurinë dhe duke matur makespan, distancën, vonesën urgjente dhe kohën CPU. Këto janë metrika të veçanta. Një strategji mund të reduktojë CPU-në dhe të shtojë hapa simulimi.

<a name="modeli"></a>

## 3. Formulimi matematikor

Le të jetë $G=(V,E)$ rrjeti me katër fqinjë, $B_t$ bashkësia e qelizave të bllokuara në hapin $t$, dhe $p_i(t)$ pozicioni i robotit $i$. Për një lëvizje të përbashkët zbatohen kushtet:

$$
p_i(t+1)\in\{p_i(t)\}\cup N_G(p_i(t)),\quad p_i(t+1)\notin B_t,
$$

$$
p_i(t+1)\ne p_j(t+1),\qquad
\neg\bigl(p_i(t+1)=p_j(t)\land p_j(t+1)=p_i(t)\bigr),\quad i\ne j.
$$

Detyra $j$ përshkruhet nga koha e publikimit $a_j$, pika e marrjes $u_j$, pika e dorëzimit $v_j$ dhe prioriteti $q_j$. Nëse përfundon në $C_j$, vonesa është $C_j-a_j$. Makespan për një skenar të përfunduar është $\max_j C_j$. Distanca totale numëron lëvizjet, jo pritjet:

$$
D=\sum_t\sum_i \mathbf{1}\{p_i(t+1)\ne p_i(t)\}.
$$

<a name="magazina"></a>

## 4. Magazina dhe modeli i simulimit

Konfigurimi standard përdor rrjetin **20 × 20**, pesë robotë, rafte fikse, pesë pengesa lëvizëse dhe 40 detyra. Prioritetet e zakonshme janë 1 dhe 3. Roboti kalon nga marrja në dorëzim pas mbërritjes në pikën e marrjes dhe mban vetëm një pako. Testet e shkallëzimit përfshijnë **20 × 20 me 8 robotë** dhe **30 × 30 me 5 ose 10 robotë**. Ndryshimi i hartës prek si distancat, ashtu edhe pengesat.

<a name="arkitektura"></a>

## 5. Arkitektura e sistemit

`gui.py` krijon simulatorin dhe gjeneratorin e detyrave. Reset krijon instanca të reja. Në çdo tick simulatori lëviz pengesat, thërret allocator-in dhe ekzekuton planin. GUI-ja lexon gjendjen pas lëvizjeve dhe publikon detyrat e reja për tick-et pasuese.

```mermaid
flowchart LR
    E["Mjedisi dhe detyrat"] --> A["Allocator"]
    A --> G["Qëllimi pickup ose delivery"]
    G --> P["Backend i planifikimit"]
    P --> V["Kontroll dhe ekzekutim"]
    V --> E
    V --> U["GUI, metrika dhe CSV"]
```

| Backend në GUI | Allocator | Roli |
| --- | --- | --- |
| Spatial A* | Auction, Hungarian V3/V4, MARL Dynamic 20 | Planifikim hapësinor dhe shmangie reaktive |
| Congestion-aware Cooperative A* | Hungarian V4 | Rezervime kohë-hapësinore në çdo tick |
| Event-triggered A* with cycle recovery | Hungarian V4 | Ripërdorim dhe çlirim i bllokuesve |
| Robust Event-Triggered Cooperative A* | Hungarian V4 | Kontroll korridori dhe rotacion i sigurt |

Konfigurimi fillestar mbetet **Spatial A* / MARL Dynamic 20**. Kandidati origjinal Event-Triggered dhe Traffic-aware V3 janë variante eksperimentale të veçanta. **Saved Allocator Benchmarks** lexon rezultatet historike të allocator-ëve me Spatial A*.

<a name="algoritmet"></a>

## 6. Algoritmet dhe projektimi

### Spatial A*
`src/pathfinding.py` përdor heap, kosto të njohura dhe lidhje prindërore. Zgjeron qelizat sipas $f(n)=g(n)+h(n)$, ku $h(n)=|r_n-r_g|+|c_n-c_g|$. Kjo heuristikë është një kufi i poshtëm i distancës në rrjet me katër fqinjë. Kur një raft pengon rrugën direkte, A* gjen një devijim në hartën aktuale. Simulatori hapësinor trajton më pas ndërveprimet mes robotëve me kontrolle lokale dhe yielding.

### Cooperative A*
`src/cooperative_astar.py` kërkon në gjendje $(v,t)$ me veprime lëvizjeje ose pritjeje. Tabela ruan rezervime për qelizat dhe brinjët e planeve të zgjedhura më herët. Një robot mund të hyjë në një qelizë të sapoliruar, por nuk mund të kalojë në të njëjtën brinjë në drejtim të kundërt. Renditja e robotëve dhe horizonti mund të fshehin zgjidhje të realizueshme. Baza `src/cooperative_simulation_congestion_experimental.py` rindërton planin çdo tick.

### Event-Triggered Rolling-Horizon Cooperative A*
`src/event_triggered_cooperative.py` përdor horizontin 12 dhe ruan deri në katër tick-e të një plani të përbashkët sipas konfigurimit të parazgjedhur. Ndryshimi i objektivit, skadimi, ngecja ose një lëvizje e pavlefshme shkakton rindërtim. Për shembull, një pengesë që hyn në destinacionin e planifikuar e zhvlerëson hapin e radhës. Kjo kursen kërkime kur situata mbetet e qëndrueshme.

```mermaid
flowchart TD
    A["Përditëso pengesat dhe objektivat"] --> B{"Prefiksi ende i vlefshëm?"}
    B -->|Po| C["Ripërdor lëvizjen e radhës"]
    B -->|Jo| D["Rindërto planin Cooperative A*"]
    C --> E["Verifiko lëvizjen e përbashkët"]
    D --> E
```

### Cycle Recovery
`src/recovery_event_triggered.py` mban një histori të kufizuar me pozicionet e flotës nën të njëjtat objektiva. Kur konfigurimet përsëriten, përparësia e përkohshme lejon një robot të avancojë dhe zinxhiri i bllokuesve zhvendoset drejt një vendi bosh. Në skenarin 94400, robotët lëviznin pa dorëzuar detyra. Rindërtimi i thjeshtë përsëriste ciklin. Çlirimi me zinxhir varet nga disponueshmëria e një qelize bosh.

### Robust Corridor Coordination dhe Goal Rotations
`src/robust_event_triggered.py` gjen zinxhirin më të gjatë të brinjëve urë mes hyrjeve të zonave. Lejon vetëm një robot në kalim në një moment dhe përdor prioritetin urgjent mes kandidatëve për hyrje. Mund të lirojë daljen duke zhvendosur një zinxhir drejt një vendi bosh. Një cikël legal me së paku katër qëllime fqinje mund të ekzekutohet në një tick. Kjo zgjidh unazën e mbushur me katër robotë ndërsa një shkëmbim me dy robotë mbetet i ndaluar. Ndryshimet e propozimit kontrollohen në mënyrë atomike dhe prefiksi në cache zhvlerësohet.

```mermaid
flowchart LR
    A["Dy hyrje konkurrojnë për korridorin"] --> B["Zgjidh një robot për kalim"]
    B --> C{"Dalja e bllokuar?"}
    C -->|Jo| D["Propozo avancim"]
    C -->|Po| E{"Zinxhir drejt qelizës së lirë?"}
    E -->|Po| F["Propozo zhvendosjen e zinxhirit"]
    E -->|Jo| W["Prit në mënyrë të sigurt"]
    D --> G["Verifiko lëvizjen e përbashkët"]
    F --> G
```

### Hungarian V3/V4
V3 përdor matricën $c_{ij}=d(p_i,u_j)+d(u_j,v_j)$ dhe shton kolona dummy për robotët që mbeten pa detyrë. Zgjidhja për çdo nivel prioriteti minimizon:

$$
\min_x\sum_{i,j}c_{ij}x_{ij},\qquad
x_{ij}\in\{0,1\},\quad \sum_jx_{ij}\le 1,\quad \sum_ix_{ij}\le 1.
$$

Në matricën e zgjeruar çdo rresht merr një kolonë, reale ose dummy. V4 më pas vlerëson përfitimin e një preemption urgjent ndaj pritjes së një roboti të zënë. Roboti në rrugë drejt marrjes mund të ricaktohet, ndërsa roboti që bart pakon vazhdon dorëzimin. Optimaliteti vlen për matricën e dhënë brenda nivelit, me kostot dhe kufizimet e saj. Ardhjet e ardhshme, rezervimet, trafiku dhe preemption pengojnë përgjithësimin e këtij rezultati te simulimi i plotë.

### Auction-Based Task Allocation
`src/auction_allocation.py` rendit ofertat e realizueshme të çifteve robot–detyrë sipas kostos hapësinore dhe pranon çiftet e pajtueshme në rendin e ofertave. Për shembull, roboti më pranë pickup-it mund ta fitojë detyrën kur nuk është marrë nga një ofertë tjetër. Kjo metodë jep një bazë të thjeshtë krahasimi dhe pranimi greedy mund të humbasë minimumin e përgjithshëm të matricës.

### Multi-Agent Reinforcement Learning dhe Double DQN
Një rrjet i përbashkët i jep pikë secilit kandidat robot–detyrë. Arbitrimi qendror zgjedh çiftet e pajtueshme. Kjo lejon që caktimi të përdorë të dhëna të flotës, ndërsa objektivat e prodhuara ekzekutohen nga simulatori Spatial A*. [Trajnimi dhe vlerësimi MARL](#marl).

```mermaid
flowchart LR
    A["Robotë të lirë dhe detyra në pritje"] --> B{"Allocator i zgjedhur"}
    B --> C["Kosto rruge dhe matching ose oferta"]
    B --> D["17 veçori dhe vlerësim Double DQN"]
    D --> E["Arbitrazh qendror"]
    C --> F["Caktim i çifteve unike"]
    E --> F
    F --> G["Planifikim drejt pickup-it"]
```

<a name="kompleksiteti"></a>

## 7. Analiza matematikore dhe kompleksiteti

$V$ është numri i qelizave, $R$ numri i robotëve, $T$ numri i detyrave në një nivel prioriteti dhe $H$ horizonti. Rrjeti ka shkallë konstante.

| Algoritmi | Koha | Hapësira |
| --- | --- | --- |
| Spatial A* | Kufiri i përafërt $O(V\log V)$ | $O(V)$ |
| Cooperative A* | $O(RVH\log(VH))$ për një rindërtim të flotës | $O(VH+RH)$ me kërkime sekuenciale |
| Event-Triggered | $O(R)$ pritshëm për validimin e një tick-u nga cache, plus rindërtimet | Kërkimi dhe rezervimet plus prefiksi i ruajtur |
| Cycle Recovery | Deri në 24 krahasime të gjendjeve $O(R)$, plus A* dhe BFS për çlirimin | $O(24R)$ histori plus hapësira e kërkimit |
| Robust | DFS për brinjët urë në $O(V+E)$ plus kërkimin e zinxhirëve në pyllin e urave. Kontrolli i ciklit të qëllimeve kushton $O(R)$ pritshëm | Grafi dhe pylli $O(V+E)$, plus propozimet dhe rezervimet |
| Hungarian | $O(R^2(T+R))$ për nivel plus kërkimet e rrugëve. V4 kryen vlerësime shtesë për preemption | $O(R(T+R))$ për matricën |
| Auction | $O(B\log B)$ për $B\le RT$ oferta, plus llogaritja e kostove | $O(B)$ |
| Double DQN | Afërsisht $O(BW+B\log B)$ për inferencë dhe arbitrazh, ku $W$ është numri i peshave dhe $B$ numri i kandidatëve. Ndërtimi i veçorive llogaritet veç | Peshat, kandidatët dhe, gjatë trajnimit, replay buffer-i |

Këto kufij ndajnë kërkimin nga vizatimi dhe administrimi i simulatorit. Nëse vetëm $K$ nga $N$ tick-e rindërtohen, kostoja e një kërkimi të plotë të flotës paguhet $K$ herë. Trafiku dinamik mund ta afrojë $K$ me $N$.

<a name="teknologjia"></a>

## 8. Implementimi dhe teknologjitë

Python implementon simulatorin dhe algoritmet, Tkinter ndërfaqen, PyTorch trajnimin dhe inferencën, ndërsa CSV ruan metrikat. GUI-ja vizaton rrugët ekzistuese ose lëvizjet e mbetura në cache pa kërkime shtesë. Baza Cooperative i hedh planet pas tick-ut. Numëruesi A* përjashton kërkimet e allocator-it dhe sondat e rastit për drejtimin e korridorit.

Nuk u gjet një rubrikë zyrtare në projekt. Tabela lidh objektivat e punës me implementimin dhe verifikimin.

| Objektivi | Burimi | Testi dhe evidenca | Kufizimi |
| --- | --- | --- | --- |
| Mjedis me disa robotë | `src/environment.py`, `src/simulation.py` | `tests/test_gui_integration.py`, konfigurimi standard me pesë robotë | Rrjet diskret i simuluar |
| Pengesa dinamike | `src/environment.py`, `src/event_triggered_cooperative.py` | Testi i zhvlerësimit të planit dhe skenarët e stresit | Trajektoret varen nga pozicionet e robotëve |
| Detyra pickup dhe delivery | `src/dynamic_tasks.py`, `src/simulation.py` | Testi i kalimit pickup–delivery, 40/40 në demonstrimin standard | Një pako për robot |
| Planifikim online A* | `src/pathfinding.py`, `src/cooperative_astar.py` | `tests/test_cooperative_astar.py`, planet nga backend-et e GUI-së | Horizont i fundëm dhe renditje prioritare |
| Shmangie përplasjesh | `src/event_triggered_cooperative.py`, `src/robust_event_triggered.py` | Testet e konflikteve në qelizë e brinjë dhe rotacionit | Siguria e lëvizjes nuk garanton përfundim në çdo hartë |
| Auction | `src/auction_allocation.py` | `final_project_check.py`, krahasimi i allocator-ëve | Përzgjedhje greedy |
| Hungarian | `src/hungarian_v3.py`, `src/hungarian_v4.py` | `final_project_check.py`, rezultatet e V3 dhe V4 | Optimalitet për matricën e dhënë |
| Prioritet urgjent | `src/hungarian_v4.py` | Testi i preemption në `tests/test_event_triggered_cooperative.py` | Vetëm para marrjes së pakos |
| MARL | `src/marl_task_policy_v4.py`, `experiments/train_marl_v4_dynamic.py` | Ngarkim i Dynamic 20 dhe inferencë gjatë testit të GUI-së | Caktim detyrash me arbitrazh qendror |
| Krahasim eksperimental | `experiments/benchmark_event_triggered.py`, `experiments/validate_robust_event_triggered.py` | CSV-të e lidhura te rezultatet standarde dhe stresi | Mostra të ndara dhe CPU e varur nga hosti |
| Kompleksitet | [Analiza](#kompleksiteti) dhe implementimet përkatëse | Kufij të ndarë nga matjet empirike | Kufijtë bazohen në rrjet me shkallë konstante |
| GUI funksionale | `gui.py`, `algorithm_comparison.py` | `tests/test_gui_integration.py`, zgjedhje backend-i, reset, përmbledhje, eksport | Kërkon Tkinter funksional |

<a name="metodologjia"></a>

## 9. Metodologjia eksperimentale

Krahasimet e çiftuara ruajnë kushtet fillestare dhe orarin e publikimeve. Trajektoret reale të pengesave mund të ndryshojnë sepse robotët ndikojnë në qelizat e disponueshme. Koha CPU mat llogaritjen në host, ndërsa tick-et matin zhvillimin e simulimit. Rastet që arrijnë kufirin raportohen bashkë me detyrat e përfunduara. Intervali 95% për studimin 500-seed vjen nga bootstrap i çifteve të seed-eve dhe përshkruan pasigurinë e efektit mesatar në atë mostër.

<a name="standard"></a>

## 10. Rezultatet standarde

**Allocator-ët.** Të gjashtë politikat përfunduan 100/100 skenarë me pesë robotë në rrjet 20 × 20, pa përplasje të regjistruara.

| Algorithm | Success | Mean finish steps | Mean robot distance | Mean normal-task completion | Mean urgent-task completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auction | 100/100 | 213.690 | 907.860 | 109.410 | 41.922 |
| Hungarian V3 | 100/100 | 213.940 | 907.890 | 109.413 | 41.824 |
| Hungarian V4 | 100/100 | **211.940** | 904.660 | 112.433 | **38.337** |
| MARL Original | 100/100 | 216.410 | 917.870 | 108.632 | 43.076 |
| MARL Dynamic 10 | 100/100 | 214.350 | 909.790 | 106.904 | 43.094 |
| MARL Dynamic 20 | 100/100 | 212.440 | **903.230** | **103.946** | 44.366 |

[CSV i allocator-ëve](results/final_marl_dynamic_benchmark.csv)

| Studimi i planifikuesit | Përfundimi | Krahasimi CPU |
| --- | --- | --- |
| Event-Triggered origjinal, 500 çifte | 500/500 për secilën metodë | 47.9% më pak CPU, intervali i çiftuar 95% 46.9%–48.7% |
| Cycle Recovery, 12 raste të reja standarde | 12/12 për secilën metodë | 1.212 s baza, 0.620 s origjinali, 0.635 s me recovery |
| Robust, 8 raste të reja standarde | 8/8 për secilën metodë | 1.164 s baza, 0.607 s Cycle Recovery, 0.605 s Robust |

Në 500 çiftet origjinale, distanca mesatare u rrit me 2.31 hapa. CSV ruan pauzat ekstreme të wall time. Përmirësimi rreth **48.0%** i Robust vjen nga **tetë** rastet e tij standarde. [500 çiftet origjinale](results/event_triggered_paired_500_from_93000.csv) · [Validimi i Cycle Recovery](results/event_triggered_recovery_validation.csv) · [Validimi Robust](results/event_triggered_robust_validation.csv)

<a name="stresi"></a>

## 11. Kongjestioni dhe testet e stresit

![Përfundimi në 10 raste të reja stresi](docs/images/stress-completion.svg)

Çdo metodë ekzekutoi të njëjtat dhjetë raste në pesë konfigurime. Përfundimi ishte **6/10** për bazën, **7/10** për Cycle Recovery dhe **10/10** për Robust. Nuk u regjistruan përplasje. Përsëritjet historike më poshtë përdorin kufirin 360 tick.

| Seed | Baseline | Cycle Recovery | Robust |
| --- | --- | --- | --- |
| 94400 | 178 tick | 358 tick | 229 tick |
| 94401 | 6/24 në kufi | 9/24 në kufi | 252 tick |
| 94402 | 3/24 në kufi | 17/24 në kufi | 239 tick |
| 95500 | 1/24 në kufi | 17/24 në kufi | 230 tick |
| 95501 | 1/24 në kufi | 12/24 në kufi | 193 tick |
| 94000 | 5/24 në kufi | 18/24 në kufi | 191 tick |
| 94001 | 3/24 në kufi | 11/24 në kufi | 242 tick |
| 94002 | 3/24 në kufi | 1/24 në kufi | 195 tick |

Në 94400 kandidati origjinal përfundoi vetëm 2/24 deri në kufi. Në unazën e mbushur, Robust dorëzoi 4/4 në një tick me një rotacion të ligjshëm. Dy bazat arritën 0/4 në kufirin 40 tick. [Stresi i mëparshëm](results/event_triggered_stress.csv) · [Gjurmët e 94400](results/event_triggered_94400_trace.json) · [Krahasimi Robust](results/event_triggered_robust_validation.csv)

<a name="marl"></a>

## 12. Trajnimi dhe vlerësimi MARL

Robotët e lirë janë agjentët e caktimit. Për secilin nga deri në tetë kandidatë në pritje ndërtohet një vektor me 17 veçori. Ai ka 12 veçori bazë robot–detyrë dhe pesë veçori të ekipit: afërsia e robotit tjetër, distanca e konkurrentit te pickup-i, avantazhi relativ, pjesa e detyrave urgjente në pritje dhe pjesa e robotëve të lirë. Një rrjet me parametra të përbashkët vlerëson kandidatët. Zgjedhja greedy qendrore u jep më së shumti një detyrë çdo roboti dhe më së shumti një robot çdo detyre.

`experiments/train_marl_v4_dynamic.py` fillon nga `models_v4/marl_v4_episode_100.pt`, përdor eksplorim, experience replay dhe rrjetet online/target. Shpërblimi me $\gamma=0.99$ për një caktim me kohëzgjatje $d$ është:

$$
G_d=\sum_{k=0}^{d-1}\gamma^k(-0.12-0.04m_k)+\gamma^{d-1}b,
$$

ku $m_k$ mat lëvizjen dhe $b$ është $24$ për dorëzim urgjent, $12$ për normal dhe $-15$ për caktim të papërfunduar në fund të episodit. Kur vazhdimi është i vlefshëm, rrjeti online zgjedh kandidatin pasues dhe rrjeti target e vlerëson:

$$
y=G_d+\gamma^d Q_{\bar\theta}\!\left(s',\arg\max_{a'}Q_\theta(s',a')\right).
$$

Termi i vazhdimit hiqet për episode terminale ose pa kandidatë pasues. Penaliteti i përplasjes në `src/marl_environment_v2.py` i përket një rruge tjetër trajnimi. Kjo politikë mëson **caktim detyrash**. Spatial A* dhe simulatori trajtojnë lëvizjen dhe sigurinë. Politika nuk ekzekuton preemption, WAIT të mësuar apo kontroll të lëvizjes.

Në batch-in e izoluar në tick 5, seed 101, Auction dhe Hungarian V4 zgjodhën **2→1, 3→4, 4→3, 5→2**. Dynamic 20 zgjodhi **1→2, 2→1, 4→4, 5→3**. Krahasimi i live run mund të ndryshojë sepse pengesat kanë lëvizur.

- **Ndjeshmëria në inferencë, 100 raste.** Modeli i plotë 212.440 tick / 903.230 distancë. Me veçoritë e ekipit të neutralizuara, 216.840 / 922.690.
- **Ablacion me fine-tuning, 30 raste.** Veçoritë e plota 213.033 / 915.200. Veçoritë e neutralizuara në trajnim dhe testim 223.500 / 958.233. Variantet ndajnë checkpoint-in fillestar. Ky eksperiment nuk mat ndryshueshmërinë mes trajnimeve të pavarura.

Të gjitha kombinimet në tabelën zero-shot më poshtë përfunduan 30/30. Dynamic 20 u përdor pa ritrajnim jashtë konfigurimit fillestar.

| Grid / robots | Auction mean steps | Hungarian V3 | Hungarian V4 | MARL Dynamic 20 |
| --- | ---: | ---: | ---: | ---: |
| 20×20 / 5 | 214.67 | **212.10** | 213.03 | 214.03 |
| 20×20 / 8 | 156.03 | 154.97 | 155.03 | **151.13** |
| 30×30 / 5 | 303.20 | **303.03** | 307.70 | 307.37 |
| 30×30 / 10 | 184.80 | 181.60 | 183.40 | **181.17** |

[Ndjeshmëria](results/team_feature_sensitivity/team_feature_sensitivity_by_seed.csv) · [Ablacioni](results/controlled_team_ablation/evaluation_by_seed.csv) · [Zero-shot](results/marl_generalization/marl_generalization_summary_30_seeds.csv)

<a name="diskutimi"></a>

## 13. Analiza krahasuese dhe diskutimi

Hungarian V4 dha mesataren më të mirë për përfundimin dhe detyrat urgjente në benchmark-un e allocator-ëve. Dynamic 20 dha distancën dhe vonesën normale më të ulët. Këto dallime përshkruajnë mostrën. Në 94400, Robust përfundoi më shpejt se Cycle Recovery dhe më ngadalë se baza. **Përfundim:** Robust është një zgjedhje opsionale që përmirësoi përfundimin në rastet e testuara të kongjestionit. Baza mbetet e dobishme për krahasim.

Best-found është minimumi i vëzhguar mes strategjive për çdo seed dhe metrikë. Delta është kostoja e kandidatit minus best-found. Hendeku relativ për kosto pozitive është `100 * delta / best_found`. Analiza retrospektive best-so-far dha distancë mesatare **907.860** për Auction dhe **876.770** kur zgjidhet rezultati më i mirë mes gjashtë politikave për secilin seed. Renditja retrospektive është konventë analize. Minimumi empirik nuk provon optimalitet global dhe nuk përfaqëson një politikë të vetme.

[Analiza best-found](results/best_found_analysis/best_found_delta_summary.csv) · [Best-so-far](results/best_so_far_tracking/best_so_far_progress_summary.csv)

<a name="kufizimet"></a>

## 14. Kufizimet dhe përmirësimet e ardhshme

- Robust trajton një korridor të detektuar. Disa bottleneck-e që ndërveprojnë, një dalje e bllokuar përgjithmonë ose një shkëmbim i pamundur në dy qeliza mbeten kufizime.
- Rezultatet varen nga skenarët, numri i robotëve dhe gjeometria. Nuk garantohet optimalitet global ose përfundim në çdo hartë.
- Testimi i mëtejshëm mund të shtojë harta me disa korridore dhe përsëritje të pavarura të trajnimit MARL.
- Matjet CPU vlejnë për hostin e testuar dhe nuk matin vonesë fizike të robotëve.

<a name="instalimi"></a>

## 15. Instalimi dhe ekzekutimi

Nga dosja e plotë e dorëzimit, përdor PowerShell dhe **Python 3.15.1 x64** me Tkinter funksional. Mbyll dritaren e kontrollit të Tkinter përpara komandave të tjera.

```powershell
python --version
python -m tkinter
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

```powershell
.\.venv\Scripts\python.exe gui.py
```

U verifikua në Windows me Tcl/Tk 9.0.4 dhe PyTorch 2.15.0+cpu. Arkivi i nxjerrë u testua me mjedisin ekzistues dhe me një mjedis të ri ku PyTorch dhe varësitë u instaluan offline nga wheel-et në cache. Instalimi online, versionet e tjera të Python dhe sistemet e tjera nuk u testuan.

**Vetëm kur mungon `init.tcl` në instalimin e audituar.** Skriptet lokale janë jashtë arkivit. Për DLL-të 9.0.4, kopjo dosjet e plota `library` nga arkivat zyrtarë [Tcl](https://github.com/tcltk/tcl/archive/refs/tags/core-9-0-4.zip) dhe [Tk](https://github.com/tcltk/tk/archive/refs/tags/core-9-0-4.zip) përkatësisht në `.venv/tcltk-9.0.4/tcl9.0` dhe `.venv/tcltk-9.0.4/tk9.0`. Pastaj nis GUI-në nga e njëjta seancë:

```powershell
$warehouseTcl = (Resolve-Path .venv\tcltk-9.0.4).Path
$env:TCL_LIBRARY = Join-Path $warehouseTcl 'tcl9.0'
$env:TK_LIBRARY = Join-Path $warehouseTcl 'tk9.0'
.\.venv\Scripts\python.exe -B gui.py
```

**Verifikimi dhe riprodhimi.** Përdor emër të ri për çdo CSV të gjeneruar.

```powershell
.\.venv\Scripts\python.exe -B final_project_check.py
.\.venv\Scripts\python.exe -B -m unittest -v tests.test_gui_integration tests.test_event_triggered_cooperative tests.test_recovery_event_triggered tests.test_robust_event_triggered
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -t .
.\.venv\Scripts\python.exe -B -m tests.test_cooperative_astar
.\.venv\Scripts\python.exe -B experiments/validate_recovery.py --output results/recovery_reproduction.csv
.\.venv\Scripts\python.exe -B experiments/validate_robust_event_triggered.py --output results/robust_reproduction.csv
```

Analizat plotësuese dhe eksperimentet e shkallëzimit:

```powershell
.\.venv\Scripts\python.exe experiments/best_found_delta_analysis.py
.\.venv\Scripts\python.exe experiments/best_so_far_tracking.py
.\.venv\Scripts\python.exe experiments/check_team_feature_sensitivity.py
.\.venv\Scripts\python.exe experiments/controlled_team_ablation.py --episodes 20 --eval-seeds 30
.\.venv\Scripts\python.exe experiments/scalability_benchmark.py --seeds 30
.\.venv\Scripts\python.exe experiments/marl_generalization_benchmark.py --seeds 30
```

<a name="demo"></a>

## 16. Udhëzues demonstrimi

1. Zgjidh **20 × 20 · 5 robots**, seed **100**. Nis **Spatial A* / MARL Dynamic 20** me 20 ms. Trego detyrat e reja dhe përdor Pause për të parë caktimet.
2. Bëj Reset, zgjidh **Congestion-aware Cooperative A*** dhe ekzekuto disa tick-e me Step. Shpjego rezervimet kohë-hapësinore dhe preemption në Hungarian V4.
3. Bëj Reset dhe zgjidh **Robust Event-Triggered Cooperative A\***. Trego ripërdorimin dhe eksportin CSV. Ekzekutimi i verifikuar dorëzoi 40/40 në 217 tick pa përplasje të regjistruara. Nëse numëruesit e korridorit janë zero, përdor rezultatet e stresit për të shpjeguar aktivizimet.
4. Krahaso studimin 500-seed të origjinalit me vlerësimin më të vogël të Robust.

**Pamje për t’u shtuar.** Nuk u gjetën pamje reale të GUI-së. Kap një pamje në mes të ekzekutimit Robust me seed 100, me robotët, pengesat dhe metrikat. Kap pastaj dritaren Summary të të njëjtit ekzekutim, me emrin e backend-it, 40/40, 217 tick dhe zero përplasje. Ruaji te `docs/images/` pasi të verifikohen.

<a name="struktura"></a>

## 17. Struktura e repository-t

- [Nisja e GUI-së](gui.py) · [Konfigurimi dhe varësitë](requirements.txt) · [Kontrolli përfundimtar](final_project_check.py)
- [Simulatori](src/simulation.py) · [Spatial A*](src/pathfinding.py) · [Cooperative A*](src/cooperative_astar.py) · [Planifikuesi Robust](src/robust_event_triggered.py)
- [Auction](src/auction_allocation.py) · [Hungarian V4](src/hungarian_v4.py) · [Trajnimi Double DQN](experiments/train_marl_v4_dynamic.py) · [Inferenca MARL](src/marl_task_policy_v4.py)
- [Eksperimentet](experiments/) · [Testet](tests/) · [Rezultatet e ruajtura](results/) · [Grafikët](docs/images/) · [Checkpoint-et Dynamic](models_v4_dynamic/)
- [Prototipi Cooperative](docs/README_COOPERATIVE_EXPERIMENT.md) · [Traffic-aware V3](docs/README_V3_SHQIP.md) · [Udhëzuesi historik](docs/archive/INSTALIMI_GUI_FINAL.txt)

```text
src/                           Simulatori, allocator-ët, planifikimi, inferenca
experiments/                   Trajnimi MARL dhe eksperimentet
models*/                       Checkpoint-et e trajnimit dhe inferencës
results/                       CSV, gjurmë dhe analiza të ruajtura
docs/images/                    Grafikë të dokumentacionit
gui.py                         Ndërfaqja Tkinter
requirements.txt               Varësia PyTorch për CPU
algorithm_comparison.py        Krahasimi i ruajtur i allocator-ëve
src/robust_event_triggered.py  Backend-i opsional Robust
experiments/validate_*.py      Riprodhimi i validimeve
tests/                         Testet e simulatorit, GUI-së dhe sigurisë
```

Për testet individuale përdor `python -m tests.test_emri` nga rrënja. Tre module `test_*.py` mbeten në `experiments/` sepse ekspozojnë ndihmës për trajnimin dhe vlerësimin historik. [Manifesti i dorëzimit](#submission-manifest).

<a name="referencat"></a>

## 18. Referencat

- Hart, Nilsson dhe Raphael. *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*. [IEEE](https://doi.org/10.1109/TSSC.1968.300136).
- Silver. *Cooperative Pathfinding*. [AAAI](https://ocs.aaai.org/Library/AIIDE/2005/aiide05-020.php).
- Kuhn. *The Hungarian Method for the Assignment Problem*. [Wiley](https://doi.org/10.1002/nav.3800020109).
- van Hasselt, Guez dhe Silver. *Deep Reinforcement Learning with Double Q-Learning*. [Punimi](https://arxiv.org/abs/1509.06461).
- *Interferometric_Mission*. Referencë vetëm për organizimin akademik dhe paraqitjen e dokumentacionit. [GitHub](https://github.com/albenaveseli/Interferometric_Mission).

Manifesti më poshtë përshkruan skedarët për këtë strukturë. Arkivi akademik i verifikuar ruan strukturën e versionit të publikuar. Dega e dorëzimit përfshin në Git skedarët e listuar, dy figurat SVG dhe `requirements.txt`, kështu që një clone i degës pas publikimit përmban aplikacionin dhe evidencën.

### Submission manifest

Package all files listed by `git ls-files` from the **current working tree**, so the updated `gui.py` and this README are included. The following tracked files provide core planner evidence and validation. This is the bundle for the final application, its tests, and its core planner evidence.

- Planner backends: `src/event_triggered_cooperative.py`, `src/recovery_event_triggered.py`, `src/robust_event_triggered.py`.
- Runners: `experiments/benchmark_event_triggered.py`, `experiments/stress_event_triggered.py`, `experiments/validate_recovery.py`, `experiments/validate_robust_event_triggered.py`.
- Tests: `tests/test_event_triggered_cooperative.py`, `tests/test_recovery_event_triggered.py`, `tests/test_robust_event_triggered.py`, `tests/test_gui_integration.py`.
- Evidence under `results/`: `event_triggered_paired_10_from_91000.csv`, `event_triggered_paired_100_from_92000.csv`, `event_triggered_paired_500_from_93000.csv`, `event_triggered_historical.csv`, `event_triggered_stress.csv`, `event_triggered_94400_trace.json`, `event_triggered_recovery_validation.csv`, `event_triggered_robust_validation.csv`.

The tracked files include `src/`, `experiments/`, the saved benchmarks, and all trained models. In particular, retain `models_v4_dynamic/marl_v4_dynamic_episode_20.pt` for GUI inference, `models_v4/marl_v4_episode_100.pt` for the Dynamic 20 training starting point, and `results/final_marl_dynamic_benchmark.csv` for the comparison window. The local virtual environment, old ZIP snapshots, and experimental backup copies are unnecessary for this bundle. Keep the other local research artifacts in the working workspace.
