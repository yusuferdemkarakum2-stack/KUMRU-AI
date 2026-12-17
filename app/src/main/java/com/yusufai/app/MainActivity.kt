package com.yusufai.app

import android.app.Activity
import android.os.Bundle
import android.net.Uri
import android.content.Intent
import android.graphics.Typeface
import android.widget.*
import org.json.JSONArray
import org.json.JSONObject
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

data class Knowledge(val term: String, val meaning: String, val category: String, val relations: List<String>)

class MainActivity : Activity() {
    private val data = linkedMapOf<String, Knowledge>()
    private lateinit var log: TextView
    private lateinit var input: EditText
    private lateinit var counter: TextView
    private val prefs by lazy { getSharedPreferences("yusuf_ai", MODE_PRIVATE) }

    private val requestOpenZip = 1001
    private val requestSaveZip = 1002
    private val requestOpenText = 1003

    private fun pickDocument(request: Int, mime: String, extraTypes: Array<String>? = null) {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = mime
            if (extraTypes != null) putExtra(Intent.EXTRA_MIME_TYPES, extraTypes)
        }
        startActivityForResult(intent, request)
    }

    private fun createZipDocument() {
        val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "application/zip"
            putExtra(Intent.EXTRA_TITLE, "YUSUF-AI-BILGI.zip")
        }
        startActivityForResult(intent, requestSaveZip)
    }

    @Deprecated("Legacy Activity result API is used to avoid extra AndroidX dependencies.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, dataIntent: Intent?) {
        super.onActivityResult(requestCode, resultCode, dataIntent)
        if (resultCode != RESULT_OK) return
        val uri = dataIntent?.data ?: return
        when (requestCode) {
            requestOpenZip -> readZip(uri)
            requestSaveZip -> writeZip(uri)
            requestOpenText -> readText(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        load()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(16, 16, 16, 12)
            setBackgroundColor(0xFF101014.toInt())
        }
        val title = TextView(this).apply {
            text = "YUSUF AI"
            textSize = 24f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(0xFFFFFFFF.toInt())
        }
        counter = TextView(this).apply {
            textSize = 12f
            setTextColor(0xFFBBBBBB.toInt())
            setPadding(0, 4, 0, 10)
        }
        log = TextView(this).apply {
            textSize = 15f
            setTextColor(0xFFFFFFFF.toInt())
            setPadding(12, 12, 12, 12)
        }
        val scroll = ScrollView(this).apply {
            addView(log)
            setBackgroundColor(0xFF202027.toInt())
        }
        input = EditText(this).apply {
            hint = "Mesaj veya kelime | anlam | kategori | ilişkiler"
            setTextColor(0xFFFFFFFF.toInt())
            setHintTextColor(0xFF999999.toInt())
            minLines = 2
        }
        val row1 = LinearLayout(this)
        row1.addView(button("Gönder") { send() }, LinearLayout.LayoutParams(0, -2, 1f))
        row1.addView(button("Öğret") { teach() }, LinearLayout.LayoutParams(0, -2, 1f))
        val row2 = LinearLayout(this)
        row2.addView(button("ZIP aç") { pickDocument(requestOpenZip, "*/*", arrayOf("application/zip", "application/octet-stream")) }, LinearLayout.LayoutParams(0, -2, 1f))
        row2.addView(button("ZIP kaydet") { createZipDocument() }, LinearLayout.LayoutParams(0, -2, 1f))
        root.addView(title)
        root.addView(counter)
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(input)
        root.addView(row1)
        root.addView(row2)
        root.addView(button("Metin dosyası ekle") { pickDocument(requestOpenText, "*/*", arrayOf("text/plain", "text/markdown", "application/octet-stream")) })
        setContentView(root)
        add("Yusuf AI", "Merhaba! Bana kelime öğretebilir, kayıtlı bilgilerimi sorabilir ve ZIP yedeği alabilirsin.")
        add("Bilgi", "Bu ilk APK yerel bilgi sohbetini çalıştırır. Transformer ağırlıklarını Android'de çalıştıran motor henüz eklenmedi.")
        updateCounter()
    }

    private fun button(label: String, action: () -> Unit) = Button(this).apply {
        text = label
        setOnClickListener { action() }
    }
    private fun norm(s: String) = s.trim().lowercase().replace(Regex("\\s+"), " ")
    private fun add(who: String, message: String) { log.append("\n" + who + "\n" + message + "\n") }
    private fun updateCounter() { counter.text = "Yerel bilgi hafızası: " + data.size + " kayıt" }

    private fun send() {
        val q = input.text.toString().trim()
        if (q.isEmpty()) return
        add("Sen", q)
        add("Yusuf AI", answer(q))
        input.text.clear()
    }

    private fun teach() {
        val p = input.text.toString().split("|").map { it.trim() }
        if (p.size < 2 || p[0].isEmpty() || p[1].isEmpty()) {
            add("Yusuf AI", "Biçim: kelime | anlam | kategori | ilişkiler")
            return
        }
        val item = Knowledge(p[0], p[1], p.getOrNull(2)?.ifEmpty { "genel" } ?: "genel",
            p.getOrNull(3)?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() } ?: emptyList())
        data[norm(item.term)] = item
        save()
        add("Yusuf AI", "Öğrendim: " + item.term + " → " + item.meaning)
        input.text.clear()
        updateCounter()
    }

    private fun answer(message: String): String {
        val q = norm(message).removeSuffix("?").removeSuffix(".")
        if (q == "merhaba" || q == "selam" || q == "hey") return "Merhaba! Sana nasıl yardımcı olabilirim?"
        val term = q.replace(Regex("\\s+(nedir|ne demek|anlamı ne)$"), "").trim()
        data[term]?.let { return format(it) }
        val words = q.split(Regex("[^\\p{L}\\p{N}]+")).filter { it.length > 1 }.toSet()
        val matches = data.values.map { item ->
            val all = (item.term + " " + item.meaning + " " + item.relations.joinToString(" "))
                .lowercase().split(Regex("[^\\p{L}\\p{N}]+")).toSet()
            item to words.intersect(all).size
        }.filter { it.second > 0 }.sortedByDescending { it.second }.take(3)
        if (matches.isNotEmpty()) return matches.joinToString("\n") { format(it.first) }
        return "Bu konuda henüz kayıtlı bilgim yok. Öğretmek için kelime | anlam | kategori | ilişkiler biçimini kullan."
    }

    private fun format(item: Knowledge): String {
        val rel = if (item.relations.isEmpty()) "" else "\nİlişkiler: " + item.relations.joinToString(", ")
        return item.term + ": " + item.meaning + rel + "\nKategori: " + item.category
    }

    private fun save() {
        val arr = JSONArray()
        data.values.forEach { item ->
            arr.put(JSONObject().put("term", item.term).put("meaning", item.meaning)
                .put("category", item.category).put("relations", JSONArray(item.relations)))
        }
        prefs.edit().putString("entries", arr.toString()).apply()
    }
    private fun load() {
        val arr = JSONArray(prefs.getString("entries", "[]"))
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val rel = o.optJSONArray("relations") ?: JSONArray()
            val item = Knowledge(o.getString("term"), o.getString("meaning"), o.optString("category", "genel"),
                (0 until rel.length()).map { rel.optString(it) })
            data[norm(item.term)] = item
        }
    }

    private fun readZip(uri: Uri) {
        try {
            contentResolver.openInputStream(uri)?.use { stream ->
                ZipInputStream(stream).use { zip ->
                    var found = false
                    var item = zip.nextEntry
                    while (item != null) {
                        if (!item.isDirectory && item.name == "knowledge/knowledge.json") {
                            val root = JSONObject(zip.readBytes().toString(Charsets.UTF_8))
                            val obj = root.optJSONObject("entries") ?: JSONObject()
                            val keys = obj.keys()
                            while (keys.hasNext()) {
                                val k = keys.next()
                                val v = obj.getJSONObject(k)
                                val rel = v.optJSONArray("relations") ?: JSONArray()
                                val entry = Knowledge(v.getString("term"), v.getString("meaning"),
                                    v.optString("category", "genel"), (0 until rel.length()).map { rel.optString(it) })
                                data[norm(entry.term)] = entry
                            }
                            found = true
                        }
                        zip.closeEntry()
                        item = zip.nextEntry
                    }
                    if (found) { save(); updateCounter(); add("Yusuf AI", "Bilgi ZIP'i içe aktarıldı.") }
                    else add("Yusuf AI", "ZIP içinde knowledge/knowledge.json bulunamadı.")
                }
            }
        } catch (e: Exception) { add("Hata", "ZIP okunamadı: " + e.message) }
    }

    private fun writeZip(uri: Uri) {
        try {
            val obj = JSONObject()
            data.forEach { (k, v) ->
                obj.put(k, JSONObject().put("term", v.term).put("meaning", v.meaning)
                    .put("category", v.category).put("relations", JSONArray(v.relations))
                    .put("source", "Android kullanıcı kaydı").put("confidence", 0.8))
            }
            val payload = JSONObject().put("version", 1).put("entries", obj).toString(2)
            contentResolver.openOutputStream(uri)?.use { stream ->
                ZipOutputStream(stream).use { zip ->
                    zip.putNextEntry(ZipEntry("knowledge/knowledge.json"))
                    zip.write(payload.toByteArray(Charsets.UTF_8))
                    zip.closeEntry()
                }
            }
            add("Yusuf AI", "ZIP yedeği oluşturuldu.")
        } catch (e: Exception) { add("Hata", "ZIP yazılamadı: " + e.message) }
    }

    private fun readText(uri: Uri) {
        try {
            val text = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            var count = 0
            text.lines().forEach { line ->
                val p = line.split("|").map { it.trim() }
                if (p.size >= 2 && p[0].isNotEmpty() && p[1].isNotEmpty()) {
                    val item = Knowledge(p[0], p[1], p.getOrNull(2)?.ifEmpty { "genel" } ?: "genel",
                        p.getOrNull(3)?.split(",")?.map { it.trim() }?.filter { it.isNotEmpty() } ?: emptyList())
                    data[norm(item.term)] = item
                    count++
                }
            }
            save(); updateCounter()
            add("Yusuf AI", "Metin dosyasından " + count + " bilgi kaydı alındı.")
        } catch (e: Exception) { add("Hata", "Dosya okunamadı: " + e.message) }
    }
}
