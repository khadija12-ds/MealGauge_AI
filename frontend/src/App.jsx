import { useEffect, useMemo, useState } from 'react'
import { Activity, BarChart3, Bot, Boxes, BrainCircuit, ChevronRight, Database, Download, LayoutDashboard, Menu, RefreshCw, Server, Sparkles, Utensils, X } from 'lucide-react'
import { ResponsiveContainer, AreaChart, Area, CartesianGrid, XAxis, YAxis, Tooltip, BarChart, Bar, ScatterChart, Scatter, ZAxis } from 'recharts'
import { askAssistant, getDashboard, getHealth, predictWaste } from './services'

const pages = [
  ['Executive Overview', LayoutDashboard], ['Dataset Explorer', Database],
  ['Analytics Studio', BarChart3], ['Model Intelligence', BrainCircuit],
  ['Prediction Studio', Sparkles], ['AI Knowledge Assistant', Bot], ['System & Project', Server]
]
const fmt = (v, n=2) => Number.isFinite(Number(v)) ? Number(v).toLocaleString(undefined,{maximumFractionDigits:n}) : 'N/A'
function Metric({label,value,sub}) { return <div className="metric"><span>{label}</span><strong>{value ?? 'N/A'}</strong>{sub && <small>{sub}</small>}</div> }
function Panel({title,children,extra}) { return <section className="panel"><div className="panel-head"><h3>{title}</h3>{extra}</div>{children}</section> }
function Empty({children='No data available.'}) { return <div className="empty">{children}</div> }

export default function App() {
  const [page,setPage]=useState('Executive Overview')
  const [data,setData]=useState(null), [health,setHealth]=useState(null), [error,setError]=useState('')
  const [busy,setBusy]=useState(false), [apiBaseHint,setApiBaseHint]=useState(false)
  const [mobileOpen,setMobileOpen]=useState(false)
  const [selectedCols,setSelectedCols]=useState([])
  const [xCol,setXCol]=useState('')
  const [groupCol,setGroupCol]=useState('')
  const [metric,setMetric]=useState('RMSE')
  const [form,setForm]=useState({})
  const [prediction,setPrediction]=useState(null), [question,setQuestion]=useState('')
  const [answer,setAnswer]=useState(''), [chatBusy,setChatBusy]=useState(false)
  const refresh=async()=>{
    setBusy(true); setError('')
    try { const [d,h]=await Promise.all([getDashboard(),getHealth()]); setData(d);setHealth(h);setSelectedCols(d.columns||[]);setXCol(d.numeric_columns?.[0]||'');setGroupCol(d.categorical_columns?.[0]||''); }
    catch(e){setError(e.message);setApiBaseHint(true)}
    finally{setBusy(false)}
  }
  useEffect(()=>{refresh()},[])
  const train=data?.train||[]
  const metrics=data?.metrics||[]
  const numeric=data?.numeric_columns||[]
  const categorical=data?.categorical_columns||[]
  const target='food_waste_kg'
  const wasteBins=useMemo(()=>{
    if(!train.length || !train.some(r=>r[target]!=null)) return []
    const vals=train.map(r=>Number(r[target])).filter(Number.isFinite), min=Math.min(...vals), max=Math.max(...vals), bins=12, width=(max-min||1)/bins
    return Array.from({length:bins},(_,i)=>({range:`${fmt(min+i*width,0)}–${fmt(min+(i+1)*width,0)}`,count:vals.filter(v=>i===bins-1?v>=min+i*width:v>=min+i*width&&v<min+(i+1)*width).length}))
  },[train])
  const profile=useMemo(()=> (data?.columns||[]).map(c=>({column:c,type:data?.dtypes?.[c]||'—',nonNull:data?.non_null?.[c]??0,missing:data?.missing?.[c]??0,unique:data?.unique?.[c]??0})),[data])
  const scatter=train.filter(r=>Number.isFinite(Number(r[xCol]))&&Number.isFinite(Number(r[target]))).slice(0,1500).map(r=>({x:Number(r[xCol]),y:Number(r[target])}))
  const groups=useMemo(()=>{
    if(!groupCol) return []
    const m=new Map(); train.forEach(r=>{const k=String(r[groupCol]??'Unknown');const v=Number(r[target]);if(Number.isFinite(v)){const a=m.get(k)||{group:k,total:0,count:0};a.total+=v;a.count++;m.set(k,a)}})
    return [...m.values()].map(a=>({group:a.group,mean:a.total/a.count,count:a.count})).sort((a,b)=>b.mean-a.mean).slice(0,20)
  },[train,groupCol])
  const featureFields=data?.prediction_fields||[]
  useEffect(()=>{if(data?.prediction_defaults)setForm(data.prediction_defaults)},[data])
  const download=()=>{const cols=selectedCols.length?selectedCols:data?.columns||[];const rows=train.map(r=>cols.map(c=>JSON.stringify(r[c]??'')).join(','));const csv=[cols.join(','),...rows].join('\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='mealgauge_filtered_dataset.csv';a.click();URL.revokeObjectURL(url)}
  const doPredict=async(e)=>{e.preventDefault();setPrediction(null);try{const p=await predictWaste(form);setPrediction(p.prediction)}catch(e){setError(e.message)}}
  const doAsk=async(e)=>{e.preventDefault();if(!question.trim())return;setChatBusy(true);setAnswer('');try{const r=await askAssistant(question.trim());setAnswer(r.answer)}catch(e){setAnswer(`Assistant unavailable: ${e.message}`)}finally{setChatBusy(false)}}
  const content=()=>{
    if(!data)return <div className="empty">Loading dashboard data…</div>
    if(page==='Executive Overview')return <>
      <p className="lead">A quick snapshot of the dataset, food-waste patterns, and model readiness.</p>
      <div className="metrics"><Metric label="Training Records" value={fmt(data.summary?.rows,0)}/><Metric label="Available Features" value={fmt(data.summary?.features,0)}/><Metric label="Average Food Waste" value={`${fmt(data.summary?.average_waste)} kg`}/><Metric label="Total Recorded Waste" value={`${fmt(data.summary?.total_waste)} kg`}/></div>
      <div className="two-col"><Panel title="Food waste distribution">{wasteBins.length?<ResponsiveContainer width="100%" height={300}><BarChart data={wasteBins}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="range"/><YAxis/><Tooltip/><Bar dataKey="count" fill="#0f8b83" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer>:<Empty/>}</Panel><Panel title="Data quality snapshot"><div className="quality-list">{profile.filter(p=>p.missing>0).length?profile.filter(p=>p.missing>0).map(p=><div key={p.column}><span>{p.column}</span><b>{p.missing}</b></div>):<p className="success">No missing values detected in processed training data.</p>}</div><Metric label="Duplicate Rows" value={fmt(data.summary?.duplicates,0)}/></Panel></div>
      <Panel title="Latest model snapshot">{metrics.length?<div className="metrics compact"><Metric label="Best Model" value={data.summary?.best_model||'—'}/><Metric label="Lowest RMSE" value={fmt(data.summary?.best_rmse)}/><Metric label="R² Score" value={fmt(data.summary?.best_r2)}/></div>:<Empty>Model comparison file is missing.</Empty>}</Panel>
      <Panel title="Dataset preview"><DataTable rows={train.slice(0,8)} columns={data.columns}/></Panel>
    </>
    if(page==='Dataset Explorer')return <>
      <p className="lead">Inspect records, filter columns, and understand the structure of processed data.</p>
      <div className="metrics compact"><Metric label="Rows" value={fmt(train.length,0)}/><Metric label="Columns" value={fmt(data.columns?.length,0)}/><Metric label="Missing Cells" value={fmt(Object.values(data.missing||{}).reduce((a,b)=>a+b,0),0)}/></div>
      <Panel title="Choose columns"><div className="column-picker">{(data.columns||[]).map(c=><label key={c}><input type="checkbox" checked={selectedCols.includes(c)} onChange={e=>setSelectedCols(old=>e.target.checked?[...old,c]:old.filter(x=>x!==c))}/>{c}</label>)}</div><button className="button secondary" onClick={download}><Download size={16}/> Download filtered CSV</button><DataTable rows={train.slice(0,100)} columns={selectedCols}/></Panel>
      <Panel title="Column profile"><DataTable rows={profile} columns={['column','type','nonNull','missing','unique']}/></Panel>
      {data.test?.length>0&&<Panel title="Test dataset preview"><DataTable rows={data.test.slice(0,20)} columns={data.test_columns}/></Panel>}
      {data.test_predictions?.length>0&&<Panel title="Generated test predictions"><DataTable rows={data.test_predictions.slice(0,30)} columns={Object.keys(data.test_predictions[0])}/></Panel>}
    </>
    if(page==='Analytics Studio')return <>
      <p className="lead">Explore relationships between kitchen operations, environment, and food waste.</p>
      <Panel title="Relationship explorer"><div className="controls"><label>X-axis variable<select value={xCol} onChange={e=>setXCol(e.target.value)}>{numeric.filter(c=>c!==target).map(c=><option key={c}>{c}</option>)}</select></label><label>Group records by<select value={groupCol} onChange={e=>setGroupCol(e.target.value)}>{categorical.map(c=><option key={c}>{c}</option>)}</select></label></div>{scatter.length?<ResponsiveContainer width="100%" height={340}><ScatterChart><CartesianGrid/><XAxis dataKey="x" name={xCol}/><YAxis dataKey="y" name="Food waste (kg)"/><ZAxis range={[40,40]}/><Tooltip cursor={{strokeDasharray:'3 3'}}/><Scatter data={scatter} fill="#0f8b83"/></ScatterChart></ResponsiveContainer>:<Empty/>}</Panel>
      <Panel title="Average food waste by category">{groups.length?<ResponsiveContainer width="100%" height={330}><BarChart data={groups} layout="vertical" margin={{left:30}}><CartesianGrid strokeDasharray="3 3"/><XAxis type="number"/><YAxis type="category" dataKey="group" width={110}/><Tooltip/><Bar dataKey="mean" fill="#356b9b" radius={[0,6,6,0]}/></BarChart></ResponsiveContainer>:<Empty/>}</Panel>
      <Panel title="Correlation matrix"><p className="muted">Correlation values for numeric features are available in the analytics API response.</p><DataTable rows={data.correlations||[]} columns={data.correlation_columns||[]}/></Panel>
    </>
    if(page==='Model Intelligence')return <>
      <p className="lead">Compare regression models using evaluation results saved by the training notebook.</p>
      <Panel title="Model comparison">{metrics.length?<><div className="controls"><label>Evaluation metric<select value={metric} onChange={e=>setMetric(e.target.value)}>{['MAE','RMSE','R2 Score'].filter(m=>metrics.some(r=>r[m]!=null)).map(m=><option key={m}>{m}</option>)}</select></label></div><DataTable rows={metrics} columns={Object.keys(metrics[0])}/><ResponsiveContainer width="100%" height={320}><BarChart data={metrics}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="Model"/><YAxis/><Tooltip/><Bar dataKey={metric} fill="#0f8b83" radius={[6,6,0,0]}/></BarChart></ResponsiveContainer><p className="success">Selected model based on lowest validation RMSE: {data.summary?.best_model||'Not available'}</p></>:<Empty>Model comparison results are missing.</Empty>}</Panel>
      <Panel title="Feature importance">{data.feature_importance?.length?<DataTable rows={data.feature_importance} columns={Object.keys(data.feature_importance[0])}/>:<Empty>Feature importance is optional and was not found.</Empty>}</Panel>
      {data.validation?.length>0&&<Panel title="Validation prediction analysis"><DataTable rows={data.validation.slice(0,50)} columns={Object.keys(data.validation[0])}/></Panel>}
    </>
    if(page==='Prediction Studio')return <>
      <p className="lead">Enter kitchen and environmental conditions to estimate food waste with the trained model.</p>
      <Panel title="Prediction inputs">{featureFields.length?<form onSubmit={doPredict}><div className="form-grid">{featureFields.map(f=><label key={f.name}>{f.label}<input required type={f.type==='number'?'number':'text'} step="any" value={form[f.name]??''} onChange={e=>setForm(old=>({...old,[f.name]:f.type==='number'?Number(e.target.value):e.target.value}))}/></label>)}</div><button className="button primary" type="submit">⚡ Predict Food Waste</button></form>:<Empty>Prediction input fields could not be loaded from the backend.</Empty>}</Panel>
      {prediction!==null&&<Panel title="Prediction result"><div className="prediction-result"><span>Estimated Food Waste</span><strong>{fmt(prediction)} kg</strong><p>Model estimate for the entered operating conditions; not a measured value.</p></div></Panel>}
    </>
    if(page==='AI Knowledge Assistant')return <>
      <p className="lead">Ask questions about the MealGauge project and dataset using retrieval-augmented project knowledge.</p>
      <Panel title="Ask MealGauge AI"><form onSubmit={doAsk}><textarea maxLength={1000} rows={4} placeholder="Which factors are included in the MealGauge dataset?" value={question} onChange={e=>setQuestion(e.target.value)}/><button className="button primary" disabled={chatBusy||!question.trim()}>{chatBusy?'Retrieving…':'Ask MealGauge AI'}</button></form>{answer&&<div className="answer"><b>AI response</b><p>{answer}</p></div>}</Panel>
      <Panel title="Suggested questions"><div className="suggestions">{['Which factors are included in the MealGauge dataset?','What is the target variable in this project?','Which machine-learning models were compared?','What does the food waste prediction represent?'].map(q=><button key={q} className="suggestion" onClick={()=>setQuestion(q)}>{q}<ChevronRight size={15}/></button>)}</div></Panel>
      <p className="muted">If hosted Ollama is unavailable, the backend can still return retrieved project context; full generated answers require an available language model.</p>
    </>
    return <>
      <p className="lead">Integration status and project workflow.</p>
      <Panel title="Integration status"><div className="status-list">{(data.components||[]).map(c=><div key={c.component}><span>{c.component}</span><b className={c.available?'success':'warning'}>{c.status}</b></div>)}<div><span>FastAPI service</span><b className={health?'success':'warning'}>{health?'Connected':'Unavailable'}</b></div></div></Panel>
      <Panel title="Project pipeline"><ol className="pipeline"><li>Data inspection and cleaning</li><li>Exploratory data analysis</li><li>Feature engineering</li><li>Decision Tree, KNN and Linear Regression model training</li><li>TF-IDF retrieval and project knowledge assistant</li><li>FastAPI backend integration</li><li>React dashboard deployment</li></ol></Panel>
      <Panel title="System information"><p><b>API:</b> {import.meta.env.VITE_API_URL||'http://127.0.0.1:8000'}</p><p><b>Frontend:</b> React + Vite</p><p><b>Backend:</b> FastAPI</p><p className="muted">Model estimates, observed values, correlations and feature importance should be interpreted separately.</p></Panel>
    </>
  }
  return <div className="app-shell">
    <aside className={`sidebar ${mobileOpen?'open':''}`}><div className="brand"><div className="brand-icon"><Utensils size={21}/></div><div><b>MealGauge AI</b><small>SMART FOOD-WASTE INTELLIGENCE</small></div><button className="mobile-close" onClick={()=>setMobileOpen(false)}><X/></button></div><div className="nav-label">WORKSPACE</div><nav>{pages.map(([name,Icon])=><button key={name} className={page===name?'nav-item active':'nav-item'} onClick={()=>{setPage(name);setMobileOpen(false)}}><Icon size={18}/><span>{name}</span></button>)}</nav><div className="sidebar-bottom"><span className={`pulse ${health?'online':'offline'}`}/>{health?'FastAPI connected':'Backend connection pending'}<small>MealGauge AI • Data Science Project</small></div></aside>
    {mobileOpen&&<div className="scrim" onClick={()=>setMobileOpen(false)}/>}
    <main className="main"><header className="topbar"><button className="menu-button" onClick={()=>setMobileOpen(true)}><Menu/></button><span>MEALGAUGE WORKSPACE <ChevronRight size={14}/> <b>{page}</b></span><button className="button secondary refresh" onClick={refresh} disabled={busy}><RefreshCw size={15}/>{busy?'Refreshing':'Refresh data'}</button></header>
      <div className="hero"><div className="hero-kicker">FOOD INTELLIGENCE PLATFORM</div><h1>MealGauge AI</h1><p>Smart Food Waste & Demand Prediction · Turning kitchen data into better decisions</p><div className="hero-mark"><Utensils size={64}/></div></div>
      <div className="page-title"><div><h2>{page}</h2><p>MealGauge AI analytics and decision workspace</p></div><span className="live-chip"><i/> {health?'API ONLINE':'API CHECK'}</span></div>
      {error&&<div className="error-banner"><b>Backend connection issue:</b> {error}<p>{apiBaseHint?'Check the API URL and make sure the updated FastAPI service is running.':''}</p></div>}
      {content()}
      <footer>MealGauge AI • Smart Food Waste & Demand Prediction System • React + FastAPI + Scikit-learn</footer>
    </main>
  </div>
}
function DataTable({rows=[],columns=[]}){if(!rows.length)return <Empty/>;const cols=columns?.length?columns:Object.keys(rows[0]);return <div className="table-wrap"><table><thead><tr>{cols.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{cols.map(c=><td key={c}>{r[c]===null||r[c]===undefined?'—':typeof r[c]==='object'?JSON.stringify(r[c]):String(r[c])}</td>)}</tr>)}</tbody></table></div>}
