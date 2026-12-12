with ev_col3:
      st.markdown(
          f'<div class="section-title" style="margin-bottom:8px;">'
          f'{T["an_chart_load"]}</div>',
          unsafe_allow_html=True,
      )
      top_ld = eval_metrics.get("top_loadings")
      if top_ld is None:
        ld_tmp = pd.DataFrame({
            "feature": feature_cols,
            "PC1": pca.components_[0],
            "PC2": pca.components_[1],
        })
        ld_tmp["max_abs"] = ld_tmp[["PC1", "PC2"]].abs().max(axis=1)
        top_ld = ld_tmp.sort_values("max_abs", ascending=False).head(8).iloc[::-1]

      fig_load = go.Figure()
      fig_load.add_trace(
          go.Bar(
              y=top_ld["feature"],
              x=top_ld["PC1"],
              name="PC1: Belanja Ritel",
              orientation="h",
              marker_color="#C9A24D",
              hovertemplate="<b>%{y}</b><br>PC1 Loading: %{x:.3f}<extra></extra>",
          )
      )
      fig_load.add_trace(
          go.Bar(
              y=top_ld["feature"],
              x=top_ld["PC2"],
              name="PC2: Saldo & Limit",
              orientation="h",
              marker_color="#F5F2EB",
              hovertemplate="<b>%{y}</b><br>PC2 Loading: %{x:.3f}<extra></extra>",
          )
      )
      fig_load.add_vline(x=0, line_width=1.2, line_color="#5C5343")
      fig_load.update_layout(
          barmode="group",
          paper_bgcolor="#141310",
          plot_bgcolor="#141310",
          margin=dict(l=14, r=14, t=42, b=16),
          height=330,
          legend=dict(
              orientation="h",
              yanchor="bottom",
              y=1.02,
              xanchor="left",
              x=0,
              font=dict(color="#9E978B", size=10),
          ),
          xaxis=dict(
              title="Loading Factor",
              showgrid=True,
              gridcolor="#1F1D18",
              zeroline=False,
              tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono"),
          ),
          yaxis=dict(
              showgrid=False,
              tickfont=dict(color="#F5F2EB", size=9.5, family="JetBrains Mono"),
          ),
          hoverlabel=dict(
              bgcolor="#141310",
              bordercolor="#C9A24D",
              font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
          ),
      )
      st.plotly_chart(
          fig_load, use_container_width=True, config={"displayModeBar": False}
      )
