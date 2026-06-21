import React from "react";
import { FileDown } from "lucide-react";

export default function ReportPanel({ report, accountId }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Report Export</h2>
        <span>{report?.format || "markdown"}</span>
      </div>
      <div className="report-action">
        <FileDown size={26} />
        <div>
          <strong>{accountId}</strong>
          <p>{report?.report_path || "Report will be generated after training."}</p>
        </div>
      </div>
    </section>
  );
}

