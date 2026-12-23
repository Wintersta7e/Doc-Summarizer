pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import App

// Summary view. Two states: an empty dropzone (no document) and the loaded
// two-pane view (source + distilled summary with click-to-trace provenance).
Item {
    id: screen
    objectName: "summaryScreen"

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge

    // The summary on show; empty when the document has none of the chosen type.
    readonly property var summary: screen.bridge.summary
    readonly property bool hasSummary: screen.summary.text !== undefined
    readonly property string shownType: screen.summary.summaryType ?? screen.bridge.summaryType
    // A summary is on its way: it waits for its turn, or it runs.
    readonly property bool queued: screen.bridge.summaryState === "queued"
    readonly property bool generating: screen.queued || ["running", "stopping"].includes(screen.bridge.summaryState)
    readonly property bool summaryShown: screen.hasSummary && !screen.generating
    readonly property var points: screen.summary.points ?? []
    // The sections that say something, in the order they are shown.
    readonly property var sections: ["PURPOSE", "METHOD", "RESULTS", "CONCLUSIONS"].map(name => ({
                name: name,
                points: (screen.summary.sections ?? {})[name] ?? []
            })).filter(section => section.points.length > 0)
    // Whether any point on show has a place in the source to go to.
    readonly property bool traceable: screen.points.concat(...screen.sections.map(section => section.points)).some(point => point.hasCitation)
    // The point traced to the source, as the pane's header names it; "" for none.
    property string activePoint: ""
    property int hlStart: -1
    property int hlEnd: -1

    // A new wording only of a summary that still answers today's request.
    readonly property bool rewords: screen.summary.current === true
    // A button of the waiting pane was pressed; the shell knows where each action leads.
    signal issueAction(string id, string arg)

    function cssRgba(c, a) {
        return "rgba(" + Math.round(c.r * 255) + "," + Math.round(c.g * 255) + "," + Math.round(c.b * 255) + "," + a + ")";
    }
    function escapeHtml(s) {
        return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }
    // Markdown model output must never load an image: Qt opens a file URL itself,
    // outside the engine's network access, and a host in it is a network share.
    function escapeImages(s) {
        return String(s).replace(/!\[/g, "!\\[");
    }
    function renderSource() {
        var raw = screen.bridge.extractedText;
        if (raw === "")
            return "";
        if (screen.hlStart >= 0 && screen.hlEnd > screen.hlStart) {
            const pre = escapeHtml(raw.substring(0, screen.hlStart));
            const hit = escapeHtml(raw.substring(screen.hlStart, screen.hlEnd));
            const post = escapeHtml(raw.substring(screen.hlEnd));
            const style = "background-color:" + cssRgba(Theme.accent, 0.20) + ";color:" + cssRgba(Theme.accent2, 1.0);
            return pre + "<span style='" + style + "'>" + hit + "</span>" + post;
        }
        return escapeHtml(raw);
    }
    // The banner's ways to this screen's dialogs.
    function chooseFile() {
        openDialog.open();
    }
    function saveElsewhere() {
        saveDialog.open();
    }
    // What the footer's button and the banner's Summarize again both do.
    function summarizeAgain() {
        if (screen.rewords)
            screen.bridge.regenerate();
        else
            screen.bridge.summarize();
    }
    // Highlight where ``point``, called ``label`` in the pane's header, comes from.
    function trace(label: string, point: var) {
        screen.activePoint = label;
        screen.hlStart = point.start;
        screen.hlEnd = point.end;
        srcText.text = screen.renderSource();
        // Scroll the highlighted sentence into view — on a long document it is
        // usually off-screen, so without this the trace looks like it did nothing.
        const r = srcText.positionToRectangle(screen.hlStart);
        const maxY = Math.max(0, srcText.implicitHeight - srcFlick.height);
        srcFlick.contentY = Math.max(0, Math.min(r.y - srcFlick.height / 3, maxY));
    }
    function resetProvenance() {
        screen.activePoint = "";
        screen.hlStart = -1;
        screen.hlEnd = -1;
        srcText.text = screen.renderSource();
    }

    // Of what is dragged here, the files on this machine: not text, nor a web address.
    function localFiles(urls: var): var {
        return Array.from(urls, url => url.toString()).filter(url => url.startsWith("file:"));
    }

    // The formats the app reads, as the drop zone names them.
    function formatNames() {
        return screen.bridge.supportedExtensions.map(ext => ext.slice(1).toUpperCase());
    }
    // How much text the document gave, and from how many pages where it has any.
    function sizeLine() {
        const stats = screen.bridge.docStats;
        if (stats.words === undefined)
            return "";
        const pages = stats.pages < 0 ? "" : stats.pages.toLocaleString(Qt.locale(), "f", 0) + (stats.pages === 1 ? " PAGE · " : " PAGES · ");
        return pages + stats.words.toLocaleString(Qt.locale(), "f", 0) + " WORDS · " + stats.chars.toLocaleString(Qt.locale(), "f", 0) + " CHARS";
    }

    // The status dot: what became of the last summary asked for.
    function statusKey() {
        switch (screen.bridge.summaryState) {
        case "failed":
            return "error";
        case "stopping":
        case "stopped":
            return "warn";
        default:
            return "ok";
        }
    }

    // What a waiting summary waits for. A model that did not load is not on its
    // way, so that text promises no start; the buttons under it are the way on.
    function queuedText(): string {
        switch (screen.bridge.summaryProgress.reason) {
        case "model-missing":
            return "Waiting for a model. Get one above or choose another; the summary starts by itself once it is ready.";
        case "model-downloading":
            return "Waiting for the model to download. The summary starts by itself after that.";
        case "model-loading":
            return "Waiting for the model to load. The summary starts by itself after that.";
        case "model-failed":
            return screen.bridge.engineMissing ? "The summary engine could not start, so this copy of the app cannot summarize." : "The model could not be loaded, so the summary waits. What you can do:";
        case "batch-running":
            return "Waiting for the batch to finish. The summary starts by itself after that.";
        case "finishing":
            return "Waiting for the current step to finish. The summary starts by itself after that.";
        default:
            return "";
        }
    }

    // What a running summary does: its stage, and with more than one step which
    // part it is at and, once one has finished, how long the rest may take.
    function progressText(): string {
        if (screen.bridge.summaryState === "stopping")
            return "Stopping the summary";
        const progress = screen.bridge.summaryProgress;
        const part = progress.steps > 1 ? "part " + Math.min(progress.step + 1, progress.steps) + " of " + progress.steps : "";
        return [screen.stageText(progress.stage), part, screen.leftText(progress.etaSec)].filter(words => words !== "").join(" · ");
    }
    function stageText(stage: string): string {
        switch (stage) {
        case "reading":
            return "Reading the document";
        case "writing":
            return "Writing the summary";
        case "combining":
            return "Putting the summary together";
        case "fallback":
            return "Writing a plain summary";
        default:
            return "Starting the summary";
        }
    }
    function leftText(sec: real): string {
        if (sec < 0)
            return "";
        return sec < 60 ? "less than a minute left" : "about " + screen.minutesText(Math.round(sec / 60)) + " left";
    }
    function elapsedText(sec: real): string {
        return screen.durationText(Math.max(0, Math.floor(sec))) + " elapsed";
    }
    function durationText(sec: int): string {
        const minutes = sec < 60 ? "" : screen.minutesText(Math.floor(sec / 60));
        return [minutes, sec < 3600 ? sec % 60 + " s" : ""].filter(words => words !== "").join(" ");
    }
    function minutesText(minutes: int): string {
        const hours = Math.floor(minutes / 60);
        if (hours === 0)
            return minutes + " min";
        return hours + " h" + (minutes % 60 === 0 ? "" : " " + minutes % 60 + " min");
    }

    // What the document became.
    function compressionLabel(): string {
        const sections = screen.sections.length;
        if (sections > 0)
            return sections + (sections === 1 ? " SECTION" : " SECTIONS");
        const points = screen.points.length;
        if (points > 0)
            return points + (points === 1 ? " POINT" : " POINTS");
        return "1 PARAGRAPH";
    }
    // How much shorter the summary is than the document, or longer; a summary on show is never nothing.
    function compressionFigure(): string {
        const saved = Math.min(99, Math.round(100 * (1 - compression.kept)));
        return (saved > 0 ? "−" : saved < 0 ? "+" : "") + Math.abs(saved) + "%";
    }
    // Where the summary on show was made, and how long that took where it is known.
    function footerText(): string {
        if (screen.queued)
            return "QUEUED";
        if (!screen.summaryShown)
            return "";
        const sec = screen.summary.elapsedSec;
        return "GENERATED LOCALLY" + (sec < 0 ? "" : " · " + screen.durationText(Math.round(sec)).toUpperCase());
    }

    Connections {
        target: screen.bridge
        function onSummaryChanged() {
            screen.resetProvenance();
            pane.contentY = 0;
        }
        function onDocChanged() {
            screen.resetProvenance();
        }
    }

    FileDialog {
        id: openDialog
        title: "Select a document"
        nameFilters: ["Documents (" + screen.bridge.supportedExtensions.map(ext => "*" + ext).join(" ") + ")", "All files (*)"]
        onAccepted: screen.bridge.loadDocument(selectedFile.toString())
    }

    // ====================================================================== //
    //  File drop, with a document open too, and the empty state
    // ====================================================================== //
    DropArea {
        id: dropArea
        anchors.top: strip.visible ? strip.bottom : parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        // Always a copy: after a move the file's owner would delete it.
        onEntered: drag => {
            if (screen.localFiles(drag.urls).length > 0)
                drag.accept(Qt.CopyAction);
            else
                drag.accepted = false;
        }
        onDropped: drop => {
            const files = screen.localFiles(drop.urls);
            drop.accept(Qt.CopyAction);
            screen.bridge.loadDocument(files[0]);
            if (files.length > 1)
                screen.bridge.toast("Only the first of " + files.length + " files is read here; use Batch for a whole folder");
        }

        Rectangle {
            id: dropZone
            visible: !screen.bridge.hasDoc
            anchors.centerIn: parent
            width: 540
            // Shorter only when the strip above leaves less room.
            height: Math.min(320, parent.height - 16)
            radius: 3
            color: dragging ? Theme.navOnBg : "transparent"
            border.width: 1
            border.color: dragging ? Theme.accent : Theme.line2
            readonly property bool dragging: dropArea.containsDrag
            readonly property bool extracting: screen.bridge.docState === "extracting"

            ColumnLayout {
                anchors.centerIn: parent
                width: parent.width - 80
                spacing: 14

                Hex {
                    Layout.alignment: Qt.AlignHCenter
                    size: 54
                    glyph: "↓"
                }
                // The file whose text is being read; Select File still takes another.
                Text {
                    objectName: "extractingText"
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    visible: dropZone.extracting
                    Layout.fillWidth: true
                    text: "Extracting text from " + screen.bridge.currentFileName + "…"
                    textFormat: Text.PlainText
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.Wrap
                    maximumLineCount: 2
                    elide: Text.ElideRight
                    color: Theme.ink
                    font.family: Theme.body
                    font.pixelSize: 17
                }
                Text {
                    visible: !dropZone.extracting
                    Layout.alignment: Qt.AlignHCenter
                    text: "Drop a document to summarize"
                    color: Theme.ink
                    font.family: Theme.serif
                    font.pixelSize: 25
                    font.weight: Font.DemiBold
                }
                Text {
                    visible: !dropZone.extracting
                    Layout.alignment: Qt.AlignHCenter
                    text: "or click to browse — " + screen.formatNames().join(", ")
                    color: Theme.faint
                    font.family: Theme.body
                    font.pixelSize: 13
                }
                Text {
                    visible: !dropZone.extracting
                    Layout.alignment: Qt.AlignHCenter
                    text: "SUPPORTED · " + screen.formatNames().join(" · ")
                    color: Theme.dim
                    font.family: Theme.mono
                    font.pixelSize: 9
                    font.letterSpacing: 1.5
                }
                ConsoleButton {
                    Layout.alignment: Qt.AlignHCenter
                    text: "Select File"
                    primary: true
                    onClicked: openDialog.open()
                }
                RowLayout {
                    Layout.alignment: Qt.AlignHCenter
                    spacing: 8
                    Rectangle {
                        width: 6
                        height: 6
                        radius: 3
                        color: Theme.brassDot
                    }
                    Text {
                        text: "Processed entirely on your machine — files never leave this device."
                        color: Theme.faint
                        font.family: Theme.body
                        font.pixelSize: 12
                    }
                }
            }
            ClickArea {
                anchors.fill: parent
                name: "Open a document"
                // Select File is this action's Tab stop: one action, one stop.
                activeFocusOnTab: false
                onActivated: openDialog.open()
            }
        }
    }

    // ====================================================================== //
    //  Loaded state
    // ====================================================================== //
    ColumnLayout {
        id: loaded
        anchors.top: strip.visible ? strip.bottom : parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 24
        spacing: 14
        visible: screen.bridge.hasDoc

        // -- Doc header ---------------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            spacing: 16
            // The file's name gives way, so the buttons beside it stay in the window.
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 10
                    Rectangle {
                        radius: 2
                        color: Theme.accent
                        Layout.preferredHeight: 18
                        Layout.preferredWidth: tag.implicitWidth + 14
                        Text {
                            id: tag
                            anchors.centerIn: parent
                            text: screen.bridge.docStats.format ?? ""
                            color: Theme.inkOnAccent
                            font.family: Theme.ui
                            font.pixelSize: 9
                            font.weight: Font.Medium
                            font.letterSpacing: 1
                        }
                    }
                    Text {
                        Layout.fillWidth: true
                        Layout.maximumWidth: Math.ceil(implicitWidth)
                        text: screen.bridge.currentFileName.toUpperCase()
                        textFormat: Text.PlainText
                        elide: Text.ElideMiddle
                        color: Theme.faint
                        font.family: Theme.mono
                        font.pixelSize: 9
                        font.letterSpacing: 1.2
                    }
                    Text {
                        text: "✕ UNLOAD"
                        color: Theme.faint
                        font.family: Theme.mono
                        font.pixelSize: 9
                        font.letterSpacing: 1
                        ClickArea {
                            anchors.fill: parent
                            name: "Unload the document"
                            onActivated: screen.bridge.unloadDocument()
                        }
                    }
                }
                Text {
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    Layout.fillWidth: true
                    text: screen.bridge.currentFileName
                    textFormat: Text.PlainText
                    elide: Text.ElideMiddle
                    color: Theme.ink
                    font.family: Theme.serif
                    font.pixelSize: 33
                    font.weight: Font.DemiBold
                }
                Text {
                    text: screen.sizeLine()
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 9
                    font.letterSpacing: 1
                }
            }
            ConsoleButton {
                objectName: "selectFileLoaded"
                text: "Select File"
                onClicked: openDialog.open()
            }
            SegmentedControl {
                options: screen.bridge.summaryTypes
                current: screen.bridge.summaryType
                onSelected: value => screen.bridge.setSummaryType(value)
            }
        }

        // -- Compression strip --------------------------------------------- //
        RowLayout {
            id: compression
            // The summary's share of the document's words; -1 while either is unknown.
            readonly property real docWords: screen.bridge.docStats.words ?? 0
            readonly property real kept: screen.summaryShown && compression.docWords > 0 ? screen.summary.words / compression.docWords : -1
            visible: screen.summaryShown
            Layout.fillWidth: true
            spacing: 12
            Text {
                text: "COMPRESSION"
                color: Theme.label2
                font.family: Theme.ui
                font.pixelSize: 9
                font.letterSpacing: 1.6
                font.weight: Font.Medium
            }
            Text {
                text: (compression.kept < 0 ? "" : compression.docWords.toLocaleString(Qt.locale(), "f", 0) + "  →  ") + screen.compressionLabel()
                color: Theme.text
                font.family: Theme.mono
                font.pixelSize: 9
                font.letterSpacing: 1
            }
            Rectangle {
                visible: compression.kept >= 0
                Layout.fillWidth: true
                Layout.preferredHeight: 2
                radius: 1
                color: Theme.block
                Rectangle {
                    objectName: "compressionBar"
                    width: parent.width * Math.min(1, compression.kept)
                    height: parent.height
                    radius: 1
                    gradient: Gradient {
                        orientation: Gradient.Horizontal
                        GradientStop {
                            position: 0
                            color: Theme.accentDeep
                        }
                        GradientStop {
                            position: 1
                            color: Theme.accent2
                        }
                    }
                }
            }
            Text {
                visible: compression.kept >= 0
                text: screen.compressionFigure()
                color: Theme.accent
                font.family: Theme.mono
                font.pixelSize: 9
                font.letterSpacing: 1
            }
        }

        // -- Two panes ----------------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            // Source pane (45/55 split via preferred-width ratio).
            CutPanel {
                Layout.preferredWidth: 45
                Layout.fillWidth: true
                Layout.fillHeight: true
                cut: 16
                fill: Theme.srcPane
                stroke: Theme.line
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10
                    SectionLabel {
                        text: "SOURCE · FULL TEXT"
                    }
                    Flickable {
                        id: srcFlick
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        contentWidth: width
                        contentHeight: srcText.implicitHeight
                        ScrollBar.vertical: ScrollBar {}
                        TextEdit {
                            id: srcText
                            width: parent.width
                            readOnly: true
                            wrapMode: Text.WordWrap
                            selectByMouse: false
                            textFormat: TextEdit.RichText
                            color: Theme.text
                            font.family: Theme.body
                            font.pixelSize: 15
                            text: screen.renderSource()
                        }
                    }
                }
            }

            // Summary pane
            CutPanel {
                Layout.preferredWidth: 55
                Layout.fillWidth: true
                Layout.fillHeight: true
                cut: 16
                fill: "transparent"
                stroke: Theme.line
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 16
                    spacing: 10
                    visible: !screen.generating
                    RowLayout {
                        Layout.fillWidth: true
                        SectionLabel {
                            text: "DISTILLED · " + screen.shownType.toUpperCase()
                        }
                        Item {
                            Layout.fillWidth: true
                        }
                        Text {
                            visible: screen.traceable
                            text: (screen.activePoint || "POINT n") + " → SOURCE"
                            color: screen.activePoint !== "" ? Theme.accent : Theme.dim
                            font.family: Theme.mono
                            font.pixelSize: 9
                            font.letterSpacing: 1
                        }
                    }

                    // Everything the summary says, in one scroll area: however long it
                    // is, the footer keeps its place.
                    Flickable {
                        id: pane
                        objectName: "summaryPane"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        contentWidth: width
                        contentHeight: content.implicitHeight
                        ScrollBar.vertical: ScrollBar {
                            id: paneBar
                            // On show, too, while nothing moves: more is to come below.
                            policy: ScrollBar.AlwaysOn
                            visible: pane.contentHeight > pane.height
                        }

                        // Bring a point the keyboard reached into view, from its top
                        // when it is taller than the pane.
                        function reveal(point: Item) {
                            const top = point.mapToItem(pane.contentItem, 0, 0).y;
                            const last = Math.max(0, pane.contentHeight - pane.height);
                            if (top < pane.contentY || point.height > pane.height)
                                pane.contentY = Math.min(top, last);
                            else if (top + point.height > pane.contentY + pane.height)
                                pane.contentY = top + point.height - pane.height;
                        }

                        ColumnLayout {
                            id: content
                            // The bar is drawn over the pane, so the text ends before it.
                            width: pane.width - paneBar.width - 4
                            spacing: 10

                            Text {
                                visible: !screen.hasSummary
                                text: "No summary yet."
                                color: Theme.faint
                                font.family: Theme.body
                                font.pixelSize: 15
                            }

                            // Lead (Detailed + Brief), or a plain summary
                            Text {
                                visible: text !== ""
                                Layout.fillWidth: true
                                text: screen.escapeImages(screen.summary.lead ?? "")
                                textFormat: Text.MarkdownText
                                wrapMode: Text.WordWrap
                                color: Theme.ink
                                font.family: Theme.serif
                                font.pixelSize: screen.shownType === "brief" ? 21 : 19
                                lineHeight: 1.35
                            }

                            Text {
                                objectName: "cutShortText"
                                Accessible.role: Accessible.StaticText
                                Accessible.name: text
                                visible: screen.summary.cutShort === true
                                Layout.fillWidth: true
                                text: "The summary reached its length limit, so it may end in the middle of a sentence."
                                wrapMode: Text.WordWrap
                                color: Theme.statusWarn
                                font.family: Theme.body
                                font.pixelSize: 13
                            }

                            // Detailed: key-point rows with hex markers
                            Repeater {
                                model: screen.points
                                delegate: Rectangle {
                                    id: point
                                    required property var modelData
                                    required property int index
                                    readonly property string label: "POINT " + (point.index + 1)
                                    readonly property bool active: screen.activePoint === point.label
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: kpRow.implicitHeight + 22
                                    radius: 3
                                    color: point.active ? Theme.navOnBg : Theme.kpRest
                                    border.width: 1
                                    border.color: point.active ? Theme.navOnRing : Theme.line
                                    RowLayout {
                                        id: kpRow
                                        x: 12
                                        y: 11
                                        width: parent.width - 24
                                        spacing: 12
                                        Hex {
                                            size: 24
                                            glyph: String(point.index + 1).padStart(2, "0")
                                            glyphSize: 10
                                            accentInner: point.active
                                        }
                                        ColumnLayout {
                                            Layout.fillWidth: true
                                            spacing: 3
                                            Text {
                                                Layout.fillWidth: true
                                                text: screen.escapeImages(point.modelData.text)
                                                textFormat: Text.MarkdownText
                                                color: Theme.inkSoft
                                                font.family: Theme.ui
                                                font.pixelSize: 14
                                                font.weight: Font.Medium
                                                wrapMode: Text.WordWrap
                                            }
                                            Text {
                                                visible: point.modelData.hasCitation
                                                text: "▸ traces to source"
                                                color: Theme.accent
                                                font.family: Theme.mono
                                                font.pixelSize: 9
                                                font.letterSpacing: 0.8
                                            }
                                        }
                                    }
                                    ClickArea {
                                        anchors.fill: parent
                                        enabled: point.modelData.hasCitation
                                        name: "Point " + (point.index + 1) + ": " + point.modelData.text
                                        onActivated: screen.trace(point.label, point.modelData)
                                        onActiveFocusChanged: {
                                            if (activeFocus)
                                                pane.reveal(point);
                                        }
                                    }
                                }
                            }

                            // Structured: PURPOSE / METHOD / RESULTS / CONCLUSIONS
                            Repeater {
                                model: screen.sections
                                delegate: Rectangle {
                                    id: section
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: secCol.implicitHeight + 22
                                    radius: 3
                                    color: Theme.kpRest
                                    ColumnLayout {
                                        id: secCol
                                        x: 8
                                        y: 11
                                        width: parent.width - 16
                                        spacing: 4
                                        Text {
                                            Layout.leftMargin: 8
                                            text: section.modelData.name
                                            color: Theme.label2
                                            font.family: Theme.ui
                                            font.pixelSize: 9
                                            font.letterSpacing: 1.6
                                            font.weight: Font.Medium
                                        }
                                        Repeater {
                                            model: section.modelData.points
                                            delegate: Rectangle {
                                                id: sectionPoint
                                                required property var modelData
                                                required property int index
                                                readonly property string label: section.modelData.name + " " + (sectionPoint.index + 1)
                                                readonly property bool active: screen.activePoint === sectionPoint.label
                                                Layout.fillWidth: true
                                                Layout.preferredHeight: spCol.implicitHeight + 10
                                                radius: 2
                                                color: sectionPoint.active ? Theme.navOnBg : "transparent"
                                                Rectangle {
                                                    visible: sectionPoint.modelData.hasCitation
                                                    width: 2
                                                    height: parent.height
                                                    color: sectionPoint.active ? Theme.accent : Theme.line2
                                                }
                                                ColumnLayout {
                                                    id: spCol
                                                    x: 8
                                                    y: 5
                                                    width: parent.width - 16
                                                    spacing: 2
                                                    Text {
                                                        Layout.fillWidth: true
                                                        text: screen.escapeImages(sectionPoint.modelData.text)
                                                        textFormat: Text.MarkdownText
                                                        color: Theme.inkSoft
                                                        font.family: Theme.body
                                                        font.pixelSize: 13
                                                        lineHeight: 1.45
                                                        wrapMode: Text.WordWrap
                                                    }
                                                    Text {
                                                        visible: sectionPoint.modelData.hasCitation
                                                        text: "▸ traces to source"
                                                        color: Theme.accent
                                                        font.family: Theme.mono
                                                        font.pixelSize: 9
                                                        font.letterSpacing: 0.8
                                                    }
                                                }
                                                ClickArea {
                                                    anchors.fill: parent
                                                    enabled: sectionPoint.modelData.hasCitation
                                                    name: section.modelData.name.charAt(0) + section.modelData.name.slice(1).toLowerCase() + " " + (sectionPoint.index + 1) + ": " + sectionPoint.modelData.text
                                                    onActivated: screen.trace(sectionPoint.label, sectionPoint.modelData)
                                                    onActiveFocusChanged: {
                                                        if (activeFocus)
                                                            pane.reveal(sectionPoint);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Trace hint
                            Text {
                                visible: screen.traceable
                                Layout.fillWidth: true
                                text: "TRACE — Select a point to follow it back to its source."
                                wrapMode: Text.WordWrap
                                color: Theme.dim
                                font.family: Theme.mono
                                font.pixelSize: 9
                                font.letterSpacing: 0.8
                            }
                        }
                    }
                }

                // In place of the content: why the summary has not started yet, or
                // how far it is.
                ColumnLayout {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    anchors.topMargin: 52
                    spacing: 6
                    visible: screen.generating

                    Text {
                        objectName: "queuedText"
                        Accessible.role: Accessible.StaticText
                        Accessible.name: text
                        Layout.fillWidth: true
                        visible: screen.queued
                        text: screen.queuedText()
                        textFormat: Text.PlainText
                        wrapMode: Text.WordWrap
                        color: Theme.label
                        font.family: Theme.body
                        font.pixelSize: 15
                    }
                    Flow {
                        Layout.fillWidth: true
                        Layout.topMargin: 6
                        spacing: 10
                        visible: waitingActions.count > 0
                        Repeater {
                            id: waitingActions
                            model: screen.bridge.summaryProgress.actions
                            delegate: ConsoleButton {
                                required property var modelData
                                objectName: "queuedAction_" + modelData.id
                                text: modelData.label
                                onClicked: screen.issueAction(modelData.id, modelData.arg)
                            }
                        }
                    }
                    Text {
                        objectName: "progressText"
                        Accessible.role: Accessible.StaticText
                        Accessible.name: text
                        Layout.fillWidth: true
                        visible: !screen.queued
                        text: screen.progressText()
                        textFormat: Text.PlainText
                        wrapMode: Text.WordWrap
                        color: Theme.label
                        font.family: Theme.body
                        font.pixelSize: 15
                    }
                    // No accessible name: it changes every second.
                    Text {
                        id: elapsed
                        objectName: "elapsedText"
                        property real now: 0
                        visible: screen.bridge.summaryState === "running"
                        text: screen.elapsedText((elapsed.now - screen.bridge.summaryProgress.startedAtMs) / 1000)
                        color: Theme.faint
                        font.family: Theme.mono
                        font.pixelSize: 11

                        Timer {
                            objectName: "elapsedTimer"
                            interval: 1000
                            repeat: true
                            triggeredOnStart: true
                            // Off, too, while another screen is on show.
                            running: elapsed.visible
                            onTriggered: elapsed.now = Date.now()
                        }
                    }
                    Skeleton {
                        Layout.fillWidth: true
                        Layout.topMargin: 10
                        visible: screen.bridge.summaryState === "running"
                    }
                }
            }
        }

        // -- Footer -------------------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            spacing: 12
            RowLayout {
                visible: madeText.text !== ""
                spacing: 8
                Rectangle {
                    width: 7
                    height: 7
                    radius: 3.5
                    color: Theme.statusColorFor(screen.statusKey())
                }
                Text {
                    id: madeText
                    text: screen.footerText()
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 9
                    font.letterSpacing: 1
                }
            }
            Item {
                Layout.fillWidth: true
            }
            ConsoleButton {
                text: screen.bridge.summaryState === "stopping" ? "Stopping…" : "Stop"
                // A load, a warm-up or a download is not this button's to end.
                visible: screen.generating && !["loading", "preparing", "downloading"].includes(screen.bridge.modelState)
                enabled: screen.queued || screen.bridge.summaryState === "running"
                onClicked: screen.bridge.cancelSummarize()
            }
            ConsoleButton {
                text: "Copy"
                enabled: screen.summaryShown
                onClicked: {
                    copyHelper.text = screen.summary.text;
                    copyHelper.selectAll();
                    copyHelper.copy();
                    screen.bridge.toast("Summary copied");
                }
            }
            ConsoleButton {
                text: screen.rewords ? "Regenerate" : "Summarize"
                // The accent marks the next useful step, so never a button that is off.
                primary: screen.bridge.canSummarize && !screen.summaryShown
                enabled: screen.bridge.canSummarize
                onClicked: screen.summarizeAgain()
            }
            ConsoleButton {
                text: "Save Summary"
                primary: screen.summaryShown
                enabled: screen.summaryShown
                onClicked: saveDialog.open()
            }
        }
    }

    // While a file is held over the open document: what a drop replaces.
    Rectangle {
        anchors.fill: loaded
        anchors.margins: -8
        visible: dropArea.containsDrag && screen.bridge.hasDoc
        radius: 3
        color: Theme.overlay
        border.width: 1
        border.color: Theme.accent

        Rectangle {
            anchors.centerIn: parent
            width: Math.min(parent.width - 32, dropLine.implicitWidth + 48)
            height: 64
            radius: 3
            color: Theme.block
            border.width: 1
            border.color: Theme.line2
            Text {
                id: dropLine
                objectName: "dropReplaces"
                anchors.centerIn: parent
                width: Math.min(implicitWidth, parent.width - 48)
                text: "Drop to replace " + screen.bridge.currentFileName
                textFormat: Text.PlainText
                elide: Text.ElideMiddle
                color: Theme.ink
                font.family: Theme.serif
                font.pixelSize: 25
                font.weight: Font.DemiBold
            }
        }
    }

    TextEdit {
        id: copyHelper
        textFormat: TextEdit.PlainText
        visible: false
    }

    FileDialog {
        id: saveDialog
        title: "Save summary"
        fileMode: FileDialog.SaveFile
        defaultSuffix: "txt"  // so a name typed without an extension still saves
        nameFilters: ["Text (*.txt)", "Word document (*.docx)"]
        onAccepted: screen.bridge.saveSummary(selectedFile.toString())
    }

    // ====================================================================== //
    //  Model strip: the model's download state and actions until it is ready.
    //  Declared last so Tab reaches Select File first.
    // ====================================================================== //
    ModelStrip {
        id: strip
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: 16
        height: strip.implicitHeight
        maxHeight: Math.max(120, screen.height * 0.45)
        bridge: screen.bridge
        visible: screen.bridge.modelState !== "ready" && !screen.bridge.firstRun.visible
    }
}
