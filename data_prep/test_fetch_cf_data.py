import io, sys, hashlib, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_cf_data as F

# 1. ENA run manifest (format seen for PRJNA638906)
tsv = ("run_accession\tsample_accession\tsecondary_sample_accession\tsample_alias\tsample_title\tlibrary_layout\t"
       "instrument_model\tread_count\tbase_count\tfastq_bytes\tfastq_md5\tfastq_ftp\n"
       "SRR12002925\tSAMN15214881\tSRS6831251\tB00873\tHuman Airway microbiota B00873\tPAIRED\tIllumina MiSeq\t"
       "112504\t1\t11573749\tabc\tftp.sra.ebi.ac.uk/vol1/fastq/SRR120/025/SRR12002925/SRR12002925.fastq.gz\n"
       "SRR2\tSAMN2\tSRS2\tX\tX\tPAIRED\tIllumina MiSeq\t1\t1\t10;20\tm1;m2\tftp.a/x_1.fastq.gz;ftp.a/x_2.fastq.gz\n")
rows = F.parse_runs_tsv(tsv)
assert rows[0]["urls"] == ["https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR120/025/SRR12002925/SRR12002925.fastq.gz"]
assert rows[1]["urls"] == ["https://ftp.a/x_1.fastq.gz", "https://ftp.a/x_2.fastq.gz"] and rows[1]["md5s"] == ["m1", "m2"]

# 2. ENA sample XML (PRJEB36034 format)
xml = b"""<?xml version="1.0"?><SAMPLE_SET><SAMPLE accession="SAMEA6449193" alias="qiita_sid_11400:11400.bat.U108.sputum">
<TITLE>11400.bat.U108.sputum</TITLE><SAMPLE_ATTRIBUTES>
<SAMPLE_ATTRIBUTE><TAG>ENA-CHECKLIST</TAG><VALUE>ERC000011</VALUE></SAMPLE_ATTRIBUTE>
<SAMPLE_ATTRIBUTE><TAG>deidentified_patient_number</TAG><VALUE>CF318</VALUE></SAMPLE_ATTRIBUTE>
<SAMPLE_ATTRIBUTE><TAG>norm_day</TAG><VALUE>18</VALUE></SAMPLE_ATTRIBUTE>
</SAMPLE_ATTRIBUTES></SAMPLE></SAMPLE_SET>"""
e = F.parse_ena_sample_xml(xml)
assert e["deidentified_patient_number"] == "CF318" and e["norm_day"] == "18" and "ENA-CHECKLIST" not in e

# 3. NCBI BioSample XML (PRJNA423040 / PRJNA1019921 formats)
nx = b"""<BioSampleSet><BioSample accession="SAMN1"><Ids><Id db_label="Sample name">2005</Id></Ids><Attributes>
<Attribute attribute_name="host_age">15.29</Attribute><Attribute attribute_name="isolate">139</Attribute>
<Attribute attribute_name="sample_number">2005</Attribute><Attribute attribute_name="sample_order">5</Attribute>
</Attributes></BioSample><BioSample accession="SAMN2"><Attributes><Attribute attribute_name="host_age">21.6</Attribute></Attributes></BioSample></BioSampleSet>"""
n = F.parse_ncbi_biosamples(nx)
assert n[0]["host_age"] == "15.29" and n[0]["sample_name"] == "2005" and len(n) == 2

# 4. Steinberg single-column-CSV sheet
buf = io.BytesIO()
pd.DataFrame({0: ["Subject,Staphylococcaceae,uid,CF,sample,ns_week", "2005-05,0.4,2005,CF,5,10", "430-15,0.001,430,Controls,15,34"]}) \
  .to_excel(buf, header=False, index=False)
d = F.read_single_column_csv_sheet(buf.getvalue())
assert list(d.columns) == ["Subject", "Staphylococcaceae", "uid", "CF", "sample", "ns_week"] and len(d) == 2

# 5. merge logic for both special cases
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    # Swiss join: sample_number + zero-padded sample_order -> Subject
    r = [{"run_accession": "R1", "sample_accession": "SAMN1", "urls": [], "md5s": []},
         {"run_accession": "R2", "sample_accession": "SAMN2", "urls": [], "md5s": []}]
    attrs = pd.DataFrame(n)
    F.merge("PRJNA1019921", r, attrs, t, d)
    m = pd.read_csv(t / "merged.csv")
    assert m.loc[m.run_accession == "R1", "CF"].item() == "CF" and m.loc[m.run_accession == "R1", "ns_week"].item() == 10

    # Raghuvanshi join: title -> reads; (patient, norm_day) -> daily clinical log
    r = [{"run_accession": "E1", "sample_accession": "S1", "sample_title": "11400.bat.U108.sputum", "urls": [], "md5s": []},
         {"run_accession": "E2", "sample_accession": "S2", "sample_title": "11400.BLANK1.1E", "urls": [], "md5s": []}]
    attrs = pd.DataFrame([{"sample_accession": "S1", "deidentified_patient_number": "CF318", "norm_day": "18"},
                          {"sample_accession": "S2", "deidentified_patient_number": "not applicable", "norm_day": "not applicable"}])
    samples = pd.DataFrame({"Sample_ID": ["11400.bat.U108.sputum"], "deidentified_patient_number": ["CF318"],
                            "norm_day": [18], "# of reads": [29000]})
    # day 18 appears twice, mimicking the real CF318 day-140 duplicate in Data Set S1
    daily = pd.DataFrame({"Patient": ["CF318", "CF318", "CF318"], "NormDay": [17, 18, 18], "morn aft": [None, None, None],
                          "Oral_IV": [None, "IV", "IV"], "Change_therapy": ["No", "Yes", "Yes"],
                          "Patient_status_14d21d": ["S", "Tr", "Tr"], "Included In Ex TrAnalysis": [None, None, None],
                          "Treatments": [None, "Bactrim", "Bactrim"], "Microbiology": [None, None, "Pseudomonas"]})
    F.merge("PRJEB36034", r, attrs, t, (samples, daily))
    m = pd.read_csv(t / "merged.csv")
    a = m[m.run_accession == "E1"].iloc[0]
    assert len(m) == 2, "duplicate patient-day must not duplicate the run"
    assert a.Patient_status_14d21d == "Tr" and a.Treatments == "Bactrim" and a.paper_read_count == 29000
    assert a.Microbiology == "Pseudomonas"

    # row-count guard: duplicated sample attributes must not duplicate runs either
    F.merge("PRJNA423040", [{"run_accession": "Q1", "sample_accession": "SAMN1", "urls": [], "md5s": []}],
            pd.DataFrame([{"sample_accession": "SAMN1", "host_age": "9"}, {"sample_accession": "SAMN1", "host_age": "9"}]), t)
    assert len(pd.read_csv(t / "merged.csv")) == 1
    assert bool(m[m.run_accession == "E2"].is_blank.item())

# 6. md5 + skip logic (no network)
with tempfile.TemporaryDirectory() as t:
    p = Path(t) / "x.fastq.gz"; p.write_bytes(b"hello")
    assert F.download_one("https://invalid.example/x", hashlib.md5(b"hello").hexdigest(), p) == "skip"
print("all tests passed")
