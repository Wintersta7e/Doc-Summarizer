import QtQuick
import App

// A list longer than its view: Tab stops here, and the keys that move through a
// document scroll it. No entry is the current one, so the list itself has the
// keyboard and a change of its entries never moves it. Set `Accessible.name`.
// An entry must know its height as it is made: a layout learns it a frame later,
// when the list has been placed by a wrong one.
ListView {
    id: view
    // Just short of a view, so the last entry read is still in sight.
    readonly property real page: view.height * 0.9

    // Ask the list for its ends: `originY` and `contentHeight` are guesses too.
    function scrollBy(distance: real): void {
        view.contentY += distance;
        if (view.atYBeginning)
            view.positionViewAtBeginning();
        else if (view.atYEnd)
            view.scrollToEnd();
    }
    // The first call lands by a guess at the height of the entries not made yet,
    // which can be short of the end; the second knows the last one.
    function scrollToEnd(): void {
        view.positionViewAtEnd();
        view.positionViewAtEnd();
    }

    clip: true
    // A new model makes its first entry the current one, whatever `currentIndex` was.
    onCurrentItemChanged: {
        if (view.currentItem === null)
            return;
        view.currentItem.focus = false;
        view.currentIndex = -1;
    }
    activeFocusOnTab: view.contentHeight > view.height
    Accessible.role: Accessible.List
    Accessible.focusable: view.activeFocusOnTab
    Keys.onPressed: event => {
        switch (event.key) {
        case Qt.Key_Down:
            view.scrollBy(40);
            break;
        case Qt.Key_Up:
            view.scrollBy(-40);
            break;
        case Qt.Key_PageDown:
            view.scrollBy(view.page);
            break;
        case Qt.Key_PageUp:
            view.scrollBy(-view.page);
            break;
        case Qt.Key_Home:
            view.positionViewAtBeginning();
            break;
        case Qt.Key_End:
            view.scrollToEnd();
            break;
        default:
            return;
        }
        event.accepted = true;
    }

    // Over the view, not among the entries, which would carry it away.
    FocusRing {
        parent: view
        z: 1
        visible: view.activeFocus
    }
}
