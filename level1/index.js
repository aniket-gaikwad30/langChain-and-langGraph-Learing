import express from "express";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import { ChatGroq } from "@langchain/groq"

dotenv.config();

if (!process.env.GEMINI_API_KEY) {
    console.error("Missing GEMINI_API_KEY in environment variables.");
    process.exit(1);
}

const app = express();

app.use(express.json());

const PORT = Number(process.env.PORT) || 3000;

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
});

const main = async ()=>{
    const responce = await ai.models.generateContentStream({
        model : "gemini-3.5-flash-lite",
        contents : "what is js in 50 words",
  
    })

   for await ( const chunk of responce){
    console.log(chunk.text);

   }
}

// main()




app.post("/chat",async (req,res)=>{
    const {prompt}=req.body
    const ai=new ChatGroq({
        model:"openai/gpt-oss-120b"
    })


    console.log(prompt)


    const result=await ai.invoke([
        {
            role:"system",
            content:"you are jarvis and my assistant"
        },
        {
            role:"human",
            content:prompt
        }
    ])
    return res.json(result.content)
})


app.get("/health", (_req, res) => {
  res.json({ status: "ok" });
});

app.listen(PORT, async () => {
  console.log(`Server is running on port ${PORT}`);
  
});